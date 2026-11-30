"""Build a resumable read-only-source ABL historical warehouse. Run from the repository root."""
import argparse
import csv
import hashlib
import importlib.util
import itertools
import json
import re
import sqlite3
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
AUDIT = HERE.parents[1] / "audits/2026-11-30_v1"
spec = importlib.util.spec_from_file_location("phase1", AUDIT / "verify_audit.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)
raw = audit.raw
YEARS = range(1972, 1981)
CUTOFF = "1981-08-30"
PILOT = (23, 12, 22)
STATS = {
    "batting": "g gs pa ab h d t hr r rbi bb ibb k hp sh sf ci sb cs gdp ubr wpa war",
    "pitching": "g gs w l s outs bf ab ha hra er r bb k hp cg sho hld ir irs wpa war ra9war",
    "fielding": "position g gs ip ipf tc po a e dp pb sba rto zr framing arm",
}
WEIGHTS = {"balanced":(35,25,15,15,10), "greatness":(45,35,10,5,5),
           "legacy":(25,20,25,20,10), "peak":(25,45,10,10,10)}
BOX_LINK = re.compile(rb"box_scores/game_box_(\d+)\.html")
MODE = {"0":"regular","2":"spring","4":"all_star","8":"future_stars"}
DDL = """
CREATE TABLE IF NOT EXISTS checkpoint(stage text primary key,signature text,elapsed_seconds real);
CREATE TABLE IF NOT EXISTS game(year integer,gid integer,day text,kind text,away integer,home integer,ar integer,hr integer,scoreboard integer,source text,primary key(year,gid));
CREATE TABLE IF NOT EXISTS event(year integer,gid integer,team integer,pid integer,kind text,value integer,primary key(year,gid,team,pid,kind));
CREATE TABLE IF NOT EXISTS team(year integer,team integer,abbr text,name text,conf integer,division integer,g integer,w integer,l integer,rs integer,ra integer,place integer,playoffs integer,title integer,manager integer,primary key(year,team));
CREATE TABLE IF NOT EXISTS person(pid integer primary key,name text,retired_at_capture integer);
CREATE TABLE IF NOT EXISTS award(year integer,day text,team integer,pid integer,code integer,finish integer,pos integer,conf integer,source_row integer primary key);
CREATE TABLE IF NOT EXISTS movement(day text,team0 integer,team1 integer,description text,source_row integer primary key);
CREATE TABLE IF NOT EXISTS diagnostic(name text primary key,payload text);
"""


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def write_rows(path, records):
    records=list(records)
    if not records:
        raise ValueError(f"Empty output {path}")
    with path.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def assert_eq(actual,expected,context):
    if actual!=expected:
        raise ValueError(f"{context}: {actual!r} != {expected!r}")


def check_inputs():
    manifest=json.loads((AUDIT/"manifest.json").read_text(encoding="utf8"))
    for a in manifest["artifacts"]:
        assert_eq(digest(AUDIT.parents[1]/a["path"]),a["sha256"],a["path"])
    with (AUDIT/"evidence/input_fingerprints.csv").open(encoding="utf8") as f:
        for r in csv.DictReader(f):
            assert_eq(digest(Path(r["path"])),r["sha256"],r["path"])
    return hashlib.sha256((digest(AUDIT/"manifest.json")+digest(Path(__file__))).encode()).hexdigest()


def stage(db,name,signature,fn):
    existing=db.execute("select signature from checkpoint where stage=?",(name,)).fetchone()
    if existing:
        assert_eq(existing[0],signature,"Use a new destination for a changed edition")
        return
    start=time.perf_counter()
    with db:
        fn()
        db.execute("insert into checkpoint values(?,?,?)",(name,signature,time.perf_counter()-start))
    print("Validated",name,flush=True)


def table_setup(db):
    db.executescript(DDL)
    for fam,fields in STATS.items():
        cols=",".join(k+(" real" if k in {"ubr","war","ra9war","framing","arm","zr","wpa"} else " integer") for k in fields.split())
        db.execute(f"create table if not exists {fam}(year integer,team integer,pid integer,kind text,stint integer,source_row integer primary key,{cols})")


def load_data(db):
    club_ids=set(audit.active_teams())
    people={int(r["player_id"]):r for r in raw("players")}
    db.executemany("insert into person values(?,?,?)",[(pid,r["first_name"]+" "+r["last_name"],int(r["retired"])) for pid,r in people.items()])
    for fam,fields in STATS.items():
        saved=[]
        for line,r in enumerate(raw("players_career_"+fam+"_stats"),1):
            y,t,p=map(int,(r["year"],r["team_id"],r["player_id"]))
            if r["league_id"]!="200" or r["level_id"]!="1" or not 1972<=y<=1981 or t not in club_ids or r.get("game_id","0")!="0":
                continue
            split=r["split_id"]
            if split not in (("0",) if fam=="fielding" else ("1","21")):
                continue
            assert p in people
            if fam=="pitching":
                assert_eq(int(r["outs"]),int(r["ip"])*3+int(r["ipf"]),"pitching outs")
            saved.append([y,t,p,"post" if split=="21" else "regular",int(r.get("stint",0)),line]+[r[k] if r[k] not in ("","NULL") else None for k in fields.split()])
        db.executemany(f"insert into {fam} values("+",".join("?"*len(saved[0]))+")",saved)
        grain="year,team,pid,kind,stint"+(",position" if fam=="fielding" else "")
        db.execute(f"create unique index {fam}_grain on {fam}({grain})")
    with (AUDIT/"evidence/franchise_season_coverage.csv").open(encoding="utf8") as f:
        managers={(r["year"],r["team_id"]):int(r["manager_id"]) for r in raw("team_history") if r["league_id"]=="200"}
        for r in csv.DictReader(f):
            db.execute("insert into team values("+",".join("?"*15)+")",[r[k] for k in ("year","team_id","abbr","franchise","subleague","division","games","wins","losses","archive_regular_runs","archive_regular_runs_allowed","place","made_playoffs","champion")]+[managers[r["year"],r["team_id"]]])
    for i,r in enumerate(raw("players_awards"),1):
        if r["league_id"]!="200" or not 1972<=int(r["year"])<=1981:
            continue
        day=f"{int(r['year']):04}-{int(r['month']):02}-{int(r['day']):02}"
        if day<=CUTOFF:
            db.execute("insert into award values(?,?,?,?,?,?,?,?,?)",(r["year"],day,r["team_id"],r["player_id"],r["award_id"],r["finish"],r["position"],r["sub_league_id"],i))
    for i,r in enumerate(raw("trade_history"),1):
        day=audit.iso(r["date"])
        if "1972-01-01"<=day<=CUTOFF and {int(r["team_id_0"]),int(r["team_id_1"])}<=club_ids:
            db.execute("insert into movement values(?,?,?,?,?)",(day,r["team_id_0"],r["team_id_1"],r["summary"],i))
    # Views keep the two time horizons and competitions explicit in every aggregation.
    db.execute("create view participation as "+ " union ".join(f"select year,team,pid,kind from {fam}" for fam in STATS))
    for fam in ("batting","pitching"):
        for scope,end in (("foundation",1980),("through_1981_08_30",1981)):
            for grain,keys in (("franchise","team,pid,kind"),("league","pid,kind")):
                sums=",".join(f"sum({k}) as {k}" for k in STATS[fam].split())
                db.execute(f"create view {scope}_{grain}_{fam} as select {keys},{sums} from {fam} where year<={end} group by {keys}")
    db.execute("create view league_season as select year,conf,count(*) clubs,sum(w) wins,sum(l) losses,sum(rs) runs,sum(playoffs) playoff_teams,sum(title) titles from team group by year,conf")


def events_from_box(data,year,gid,clubs):
    values={f:defaultdict(Counter) for f in ("batting","pitching")}
    audit.parse_post_box(data,year,clubs,values)
    for (y,t,p),s in values["batting"].items():
        if s["h"]>=5:
            yield (y,gid,t,p,"five_hits",s["h"])
    for (y,t,p),s in values["pitching"].items():
        if s["k"]>=12:
            yield (y,gid,t,p,"twelve_strikeouts",s["k"])


def archive_year(db,meta):
    y=meta["year"]
    root=f"almanac_{y}"
    with ZipFile(audit.HTML/(root+".zip")) as z:
        boards={}
        for n in z.namelist():
            m=re.fullmatch(rf"{root}/leagues/league_200_scores_({y}_\d\d_\d\d)\.html",n)
            if m:
                for g in BOX_LINK.findall(z.read(n)):
                    gid=int(g)
                    if gid in boards: raise ValueError(f"Duplicate daily link {y}/{gid}")
                    boards[gid]=m[1].replace("_","-")
        calendars=defaultdict(set)
        for t,m in itertools.product(range(1,25),range(1,13)):
            for g in BOX_LINK.findall(z.read(f"{root}/teams/team_{t}_schedule_{m}.html")):
                calendars[int(g)].add(t)
        recovered=set(calendars)-set(boards)
        assert_eq(recovered,{r["game"] for r in meta["calendar_supplements"]},"recovered games")
        for gid in sorted(set(boards)|set(calendars)):
            member=f"{root}/box_scores/game_box_{gid}.html"
            data=z.read(member)
            day=boards.get(gid) or datetime.strptime(audit.TITLE.search(data)[1].rsplit(b", ",1)[1].decode(),"%m/%d/%Y").date().isoformat()
            tids,runs=audit.extract_box(data,y,gid,day)
            a,h=tids
            if a>24 or h>24:
                kind="future_stars" if set(tids)=={147,148} else "all_star"
                assert set(tids) in ({145,146},{147,148})
            else:
                assert_eq(calendars[gid],set(tids),"both team calendars")
                kind="spring" if day<meta["regular_starts"] else "post" if day>=meta["playoff_notice"] else "regular"
            assert f"{root}/game_logs/log_{gid}.html" in z.NameToInfo
            db.execute("insert into game values(?,?,?,?,?,?,?,?,?,?)",(y,gid,day,kind,a,h,*runs,int(gid in boards),member))
            if kind=="regular":
                db.executemany("insert into event values(?,?,?,?,?,?)",events_from_box(data,y,gid,tids))
    for t,w,l,rs,ra in db.execute("select team,w,l,rs,ra from team where year=?",(y,)):
        check=db.execute("""select sum((away=? and ar>hr) or (home=? and hr>ar)),sum((away=? and ar<hr) or (home=? and hr<ar)),
          sum(case when away=? then ar else hr end),sum(case when away=? then hr else ar end) from game
          where year=? and kind='regular' and ? in (home,away)""",(t,t,t,t,t,t,y,t)).fetchone()
        assert_eq(tuple(check),(w,l,rs,ra),f"club-year {y}/{t}")


def current(db):
    games={}
    for r in raw("games"):
        if r["league_id"]!="200" or r["played"]!="1" or not r["date"].startswith("1981-") or audit.iso(r["date"])>CUTOFF: continue
        gid=int(r["game_id"]);kind=MODE[r["game_type"]]
        db.execute("insert into game values(?,?,?,?,?,?,?,?,?,?)",(1981,gid,audit.iso(r["date"]),kind,r["away_team"],r["home_team"],r["runs0"],r["runs1"],None,"csv/ootp_csv/games.csv"))
        if kind=="regular":games[gid]=r
    assert_eq(len(games),1571,"current cutoff")
    clubs=audit.active_teams()
    for r in raw("team_record"):
        t=int(r["team_id"])
        if t not in clubs:continue
        s=clubs[t]
        rs,ra=db.execute("select sum(case when away=? then ar else hr end),sum(case when away=? then hr else ar end) from game where year=1981 and kind='regular' and ? in (away,home)",(t,t,t)).fetchone()
        db.execute("insert into team values("+",".join("?"*15)+")",(1981,t,s["abbr"],s["name"].strip()+" "+s["nickname"].strip(),s["sub_league_id"],s["division_id"],r["g"],r["w"],r["l"],rs,ra,r["pos"],None,None,None))
    counters={}; events=[]
    for fam,n in (("batting","players_game_batting"),("pitching","players_game_pitching_stats")):
        ab=Counter()
        for r in raw(n):
            gid=int(r["game_id"])
            if gid not in games or r["league_id"]!="200" or r["year"]!="1981" or r["split_id"]!=("0" if fam=="batting" else "1"):continue
            t=int(r["team_id"]); p=int(r["player_id"]);ab[gid,t]+=int(r["ab"])
            k="h" if fam=="batting" else "k"
            if int(r[k]) >= (5 if fam=="batting" else 12):
                events.append((1981,gid,t,p,"five_hits" if fam=="batting" else "twelve_strikeouts",int(r[k])))
        counters[fam]=ab
    for gid,r in games.items():
        a,h=int(r["away_team"]),int(r["home_team"])
        for t,o in ((a,h),(h,a)):
            assert_eq(counters["batting"][gid,t],counters["pitching"][gid,o],f"opposing pitcher AB {gid}/{t}")
    db.executemany("insert into event values(?,?,?,?,?,?)",events)
    diff={}
    cols="pa ab h k r bb hp sh sf ci hr".split()
    for r in raw("team_batting_stats"):
        if r["league_id"]!="200" or r["split_id"]!="0" or r["year"]!="1981":continue
        t=int(r["team_id"])
        s=db.execute("select "+",".join(f"sum({k})" for k in cols)+" from batting where year=1981 and kind='regular' and team=?",(t,)).fetchone()
        delta={k:[v,int(r[k])] for k,v in zip(cols,s) if v!=int(r[k])}
        if delta:diff[t]=delta
    db.execute("insert into diagnostic values(?,?)",("1981_player_vs_team",json.dumps(diff)))


def build(dest):
    dest.mkdir(parents=True,exist_ok=True)
    signature=check_inputs()
    with sqlite3.connect(dest/"history.sqlite",timeout=120) as db:
        table_setup(db)
        stage(db,"sources",signature,lambda:load_data(db))
        evidence=json.loads((AUDIT/"evidence/validation.json").read_text())
        for meta in evidence["seasons"]:
            stage(db,str(meta["year"]),signature,lambda:archive_year(db,meta))
        stage(db,CUTOFF,signature,lambda:current(db))
        assert_eq(db.execute("select count(*) from (select distinct team,pid from participation where year<=1980)").fetchone()[0],4554,"club/player universe")
        assert_eq(dict(db.execute("select kind,count(*) from game where year<1981 group by kind")),dict(regular=17497,post=370,spring=3240,all_star=9,future_stars=9),"canonical population")
        assert_eq(db.execute("select count(*) from game where scoreboard=0").fetchone()[0],11,"recovered population")
        assert_eq(db.execute("pragma integrity_check").fetchone()[0],"ok","database integrity")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("destination",type=Path)
    build(ap.parse_args().destination)

