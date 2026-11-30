"""Verify the delivered warehouse and boards and produce the pilot's claim evidence."""
import argparse
import csv
import html
import json
import re
import sqlite3
from collections import Counter,defaultdict
from datetime import date
from pathlib import Path
from zipfile import ZipFile
from foundation import AUDIT, PILOT, WEIGHTS, audit, assert_eq, check_inputs, raw, write_rows
from boards import Study

PROBES={(0,1):("Player of the Week","Player of the Week"),(1,1):("Pitcher of the Month","Pitcher of the Month"),
        (2,1):("Batter of the Month","Batter of the Month"),(3,1):("Rookie of the Month","Rookie of the Month"),
        (9,2):("All-Star Futures Game","All-Star Futures Game"),(14,1):("Championship team","Championship Series with"),
        (15,1):("Postseason series MVP","Series MVP Award")}
FEATURES={1972:[9391,1526],1974:[9279],1975:[9348],1977:[9345],1979:[9397],1980:[9379]}


def plain(data):
    if isinstance(data,bytes):data=data.decode("utf8","replace")
    return " ".join(html.unescape(re.sub("<[^>]*>"," ",data)).split())


def save(path,content):
    path.write_text(json.dumps(content,indent=2,ensure_ascii=False)+"\n",encoding="utf8")


def awards_and_games(db,out):
    results=[];packets=[]
    for y in range(1972,1981):
        root=f"almanac_{y}"
        cache={}
        with ZipFile(audit.HTML/(root+".zip")) as z:
            for row in db.execute("select * from award where year=? order by source_row",(y,)):
                code=(row["code"],row["finish"])
                if code not in PROBES:continue
                pid=row["pid"];member=f"{root}/players/player_{pid}.html"
                if pid not in cache:
                    cache[pid]=defaultdict(list)
                    if member in z.NameToInfo:
                        for dt,entry in re.findall(rb'<td width="80px" class="dl">(\d\d/\d\d/\d{4})</td>\s*<td width="888px" class="dl wrap">(.*?)</td>',z.read(member),re.S):
                            cache[pid][dt.decode()].append(plain(entry))
                label,token=PROBES[code]
                dt=date.fromisoformat(row["day"]).strftime("%m/%d/%Y")
                links=[s for s in cache[pid][dt] if token.casefold() in s.casefold()]
                results.append(dict(year=y,day=row["day"],pid=pid,team=row["team"],code=code[0],finish=code[1],definition=label,
                                    individual_check="matched" if links else "no matching dated page entry",entry=" | ".join(links),member=member,source_row=row["source_row"]))
            for gid in FEATURES.get(y,[]):
                game=dict(db.execute("select * from game where year=? and gid=?",(y,gid)).fetchone())
                box=z.read(game["source"]);log=f"{root}/game_logs/log_{gid}.html"
                game["archive"]=(audit.HTML/(root+".zip")).as_posix()
                game["log_member"]=log
                lines=plain(z.read(log))
                game["inning_summaries"]=re.findall(r"(?:Top|Bottom) of the \d+(?:st|nd|rd|th) over - .*?(?= TOP OF| BOTTOM OF| Monday,| Tuesday,| Wednesday,| Thursday,| Friday,| Saturday,| Sunday,|$)",lines,re.I)
                # Preserve the pitch-by-pitch evidence for selected decisive or diagnostic innings only.
                targets={9391:("BOTTOM OF THE 7TH","TOP OF THE 9TH"),9279:("BOTTOM OF THE 2ND","TOP OF THE 9TH"),
                         9345:("BOTTOM OF THE 5TH",),9348:("TOP OF THE 3RD",),9379:("BOTTOM OF THE 6TH","BOTTOM OF THE 7TH","BOTTOM OF THE 8TH"),
                         9397:("BOTTOM OF THE 9TH",),1526:()}
                game["selected_half_innings"]={}
                for tag in targets[gid]:
                    start=lines.index(tag)
                    cut=re.search(r"(Top|Bottom) of the \d+(st|nd|rd|th) over -",lines[start:])
                    game["selected_half_innings"][tag]=lines[start:start+cut.start()] if cut else lines[start:]
                game["box_batting_pitching"]=plain(box[box.find(b"BATTING LINESCORE"):box.find(b"</body>")])
                packets.append(game)
    write_rows(out/"award_code_checks.csv",results)
    save(out/"game_evidence.json",packets)
    return {f"{a}/{b}":dict(Counter(r["individual_check"] for r in results if r["code"]==a and r["finish"]==b)) for a,b in PROBES}


def marroquin(db,out):
    tables={}
    for n in ("players","players_roster_status","team_roster","players_career_pitching_stats","players_salary_history"):
        tables[n]=[r for r in raw(n) if r["player_id"]=="7142" and r.get("split_id","1") in ("1","21")]
    clubs={r["team_id"] for r in tables["players_career_pitching_stats"]};tables["team_identities"]=[{k:r[k] for k in ("team_id","name","nickname","league_id","level","parent_team_id")} for r in raw("teams") if r["team_id"] in clubs]
    with ZipFile(audit.HTML/"almanac_1980.zip") as z:
        member="almanac_1980/players/player_7142.html"
        h=z.read(member)
        tables["archived_history"]=[(dt.decode(),plain(entry)) for dt,entry in re.findall(rb'<td width="80px" class="dl">(\d\d/\d\d/\d{4})</td>\s*<td width="888px" class="dl wrap">(.*?)</td>',h,re.S)]
        tables["player_page_member"]=member
    gs={str(r["gid"]):r["day"] for r in db.execute("select gid,day from game where year=1981 and kind='regular'")}
    tables["1981_official_games"]=[dict(day=gs[r["game_id"]],game=int(r["game_id"]),outs=int(r["outs"]),gs=int(r["gs"]),er=int(r["er"])) for r in raw("players_game_pitching_stats") if r["player_id"]=="7142" and r["game_id"] in gs and r["split_id"]=="1"]
    assert_eq(sum(r["outs"] for r in tables["1981_official_games"]),62,"Marroquin 1981")
    assert_eq(db.execute("select count(*) from participation where pid=7142 and year<=1980").fetchone()[0],1,"October-only participant")
    save(out/"marroquin.json",tables)


def verify(db,dest,out):
    check_inputs()
    fetch=lambda sql,*args:[dict(r) for r in db.execute(sql,args)]
    release={}
    release["checksums"]="All 221 Phase One input fingerprints and all protected audit artifacts match."
    release["games"]=fetch("select year,kind,count(*) games from game group by year,kind")
    release["calendar_recoveries"]=fetch("select * from game where scoreboard=0 order by year,gid")
    release["participants"]=fetch("select count(distinct pid) players from participation where year<=1980")[0]
    assert_eq(release["participants"]["players"],2231,"participation")
    assert_eq(len(release["calendar_recoveries"]),11,"supplements")
    # Recompute every team's record from game outcomes including the current cutoff.
    for t in fetch("select * from team"):
        result=db.execute("""select count(*),sum(case when home=? then hr>ar else ar>hr end),
          sum(case when home=? then hr else ar end),sum(case when home=? then ar else hr end) from game
          where year=? and kind='regular' and ? in (home,away)""",(t["team"],t["team"],t["team"],t["year"],t["team"])).fetchone()
        assert_eq(tuple(result),(t["g"],t["w"],t["rs"],t["ra"]),"raw team vs outcomes")
    raw_counts={}
    for fam,fields in (("batting",("pa","ab","h","hr","rbi","sb")),("pitching",("outs","w","l","s","k","er"))):
        direct=defaultdict(Counter)
        for r in raw("players_career_"+fam+"_stats"):
            if r["league_id"]=="200" and r["level_id"]=="1" and r["game_id"]=="0" and 1972<=int(r["year"])<=1980 and r["split_id"] in ("1","21"):
                direct[int(r["team_id"]),int(r["player_id"]),"regular" if r["split_id"]=="1" else "post"].update({k:int(r[k]) for k in fields})
        found=fetch("select * from foundation_franchise_"+fam)
        assert_eq(len(found),len(direct),"franchise-view key count")
        for r in found:
            assert_eq({k:r[k] for k in fields},dict(direct[r["team"],r["pid"],r["kind"]]),fam)
        raw_counts[fam]=len(found)
    release["direct_raw_franchise_competition_keys"]=raw_counts
    release["team_1981_disagreement"]=json.loads(fetch("select payload from diagnostic")[0]["payload"])
    release["historical_award_codes"]=awards_and_games(db,out)
    marroquin(db,out)
    release["1972_awards"]=fetch("select a.*,p.name from award a join person p using(pid) where year=1972 and finish=1 and code in(4,5,6,13)")
    release["1972_race_snapshots"]=[]
    for day in ("1972-07-11","1972-08-31","1972-09-25","1972-10-02"):
        for t in fetch("select * from team where year=1972"):
            games=db.execute("select count(*),sum((away=? and ar>hr) or (home=? and hr>ar)) from game where year=1972 and kind='regular' and day<=? and ? in(away,home)",(t["team"],t["team"],day,t["team"])).fetchone()
            release["1972_race_snapshots"].append(dict(day=day,club=t["abbr"],w=games[1],l=games[0]-games[1]))
    release["1972_standings"]=fetch("select * from team where year=1972 order by conf,division,place")
    release["1972_series"]=fetch("""select min(away,home) club_a,max(away,home) club_b,min(day) first_game,
      sum((away=min(away,home) and ar>hr) or (home=min(away,home) and hr>ar)) a_wins,count(*) games
      from game where year=1972 and kind='post' group by 1,2 order by min(day)""")
    scores=Study(db)
    selections=[]
    for end,name in [(1980,"foundation_1980"),(1981,"extension_1981-08-30")]:
        boards,_=scores.score(end)
        with (dest/(name+"_boards.csv")).open(encoding="utf8") as f: exported=list(csv.DictReader(f))
        exported={(int(r["team"]),int(r["pid"])):r for r in exported}
        assert_eq(set(exported),{(r["team"],r["pid"]) for r in boards},"board membership")
        for t in PILOT:
            rs=[r for r in boards if r["team"]==t]
            for r in rs:
                saved=exported[t,r["pid"]]
                for m,w in WEIGHTS.items():
                    recomputed=sum((r[c] if r[c] is not None else 50)*i/100 for c,i in zip(("cumulative","peak_greatness","longevity","impact","distinctions"),w))
                    assert abs(recomputed-float(saved[m]))<1e-9
                    assert_eq(r[m+"_rank"],int(saved[m+"_rank"]),m+" rank")
            cut=next(r["balanced"] for r in rs if r["balanced_rank"]==4)
            selections.append(dict(end=end,team=t,candidates=len(rs),missing_peak=sum(r["peak_greatness"] is None for r in rs),
                missing_peak_can_reach_fourth=[r["pid"] for r in rs if r["peak_greatness"] is None and r["balanced_hi"]>=cut],
                models={m:[r["pid"] for r in sorted(rs,key=lambda r:r[m+"_rank"])[:4]] for m in WEIGHTS}))
    release["selection_verification"]=selections
    tests=[]
    for (year,team,pid),parts in scores.b.items():
        if year!=1981 or team!=23 or parts.get("regular",{}).get("pa",0)<2:continue
        b=parts["regular"]
        b["pa"]-=2
        try:
            changed,_=scores.score(1981)
            club=sorted((r for r in changed if r["team"]==23),key=lambda r:r["balanced_rank"])
            tests.append(dict(pid_charged_two_fewer_pa=pid,first_four=[r["pid"] for r in club[:4]],
                              fourth_minus_fifth=club[3]["balanced"]-club[4]["balanced"]))
        finally:
            b["pa"]+=2
    release["1981_houston_pa_sensitivity"]=tests
    release["franchise_seasons"]=fetch("select * from team where team in(12,22,23) order by team,year")
    release["defensive_review"]=fetch("""select f.year,f.team,f.pid,n.name,f.position,f.ip*3+f.ipf outs,f.zr,f.po,f.a,f.e,f.framing,f.arm
      from fielding f join person n using(pid) where year<=1980 and team in(12,22,23) and position>1 and ip>=600 order by year,position,zr desc""")
    release["validated"]="All 240 team records, both scopes of participation, raw career sums, four weighted scores and ranks checked."
    save(out/"pilot_validation.json",release)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("destination",type=Path);parser.add_argument("evidence",type=Path)
    args=parser.parse_args();args.evidence.mkdir(exist_ok=True,parents=True)
    with sqlite3.connect((args.destination/"history.sqlite").resolve().as_uri()+"?mode=ro",uri=True) as db:
        db.row_factory=sqlite3.Row
        verify(db,args.destination,args.evidence)

