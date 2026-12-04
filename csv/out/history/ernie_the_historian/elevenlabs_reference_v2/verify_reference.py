"""Verify emitted bytes and query representative records by independent source routes."""
import argparse
from zipfile import ZipFile
from reference_common import *

def run(root):
    report=js(root/"verification.json")
    assert check_inputs()==report["input_signature"]
    files={p.name:p for p in (root/"upload").glob("*.md")}
    assert set(files)==set(report["files"])
    corpus={}
    for name,p in files.items():
        info=report["files"][name]
        assert p.stat().st_size==info["bytes"] and sha(p)==info["sha256"],name
        assert name in read(root/"UPLOAD_LIST.md")
        if info["action"]=="keep":assert sha(p)==sha(OLD/"upload"/name),name
        corpus[name]=read(p)
    directory=list(raw(COL/"catalog/players.csv"))
    ids={x["pid"] for x in directory}
    for prefix in ("70-player-encyclopedia","95-1981-08-30-player-update"):
        text="\n".join(body for n,body in corpus.items() if n.startswith(prefix))
        observed=re.findall(r"^## .+ \(ID (\d+)\)",text,re.M)
        assert len(observed)==2231 and set(observed)==ids
    results=list(raw(root/"evidence/games.csv"))
    keys={(g["year"],g["native_game_id"]):g for g in results}
    assert len(keys)==len(results)==19438
    finals=defaultdict(Counter)
    for g in results:
        if g["competition"]!="regular":continue
        for side,other in (("away","home"),("home","away")):
            t=int(g[side+"_id"]);r=int(g[side+"_runs"]);a=int(g[other+"_runs"])
            finals[int(g["year"]),t].update(w=int(r>a),l=int(r<a),rs=r,ra=a)
    with connect() as db:
        for r in db.execute("select year,team,w,l,rs,ra from team"):
            assert [finals[r["year"],r["team"]][k] for k in ("w","l","rs","ra")]==[r[k] for k in ("w","l","rs","ra")]
        official={(str(y),str(g)):(day,str(a),str(h),str(ar),str(hr)) for y,g,day,a,h,ar,hr in db.execute("select year,gid,day,away,home,ar,hr from game where kind in ('regular','post')")}
        assert {k:tuple(g[f] for f in ("date","away_id","home_id","away_runs","home_runs")) for k,g in keys.items()}==official
        for cut,view in (("1980","foundation"),("1981","through_1981_08_30")):
            for f,stat,threshold in (("batting","hr",300),("batting","h",2000),("pitching","w",200),("pitching","s",200)):
                expected={tuple(map(str,r)) for r in db.execute(f"select pid,{stat} from {view}_league_{f} where kind='regular' and {stat}>=?",(threshold,))}
                rows=[r for r in raw(root/"evidence/milestones.csv") if (r["cutoff"],r["competition"],r["metric"],r["threshold"])==(cut,"regular",stat,str(threshold))]
                assert {(r["player_id"],r["cutoff_total"]) for r in rows}==expected
        year55={(name,y) for name,y in db.execute("select name,year from batting join person using(pid) where year<=1981 and kind='regular' group by batting.pid,year having sum(hr)=55")}
        assert year55=={("Adan Reid",1973),("Jeremy Campbell",1976),("Jeremy Campbell",1977)}
        haderer=db.execute("select pid,h from through_1981_08_30_league_batting join person using(pid) where kind='regular' and name='Josh Haderer'").fetchone()
        assert haderer["h"]==1713
    assert keys["1972","1"]["away_runs"]=="1" and keys["1972","1"]["home_runs"]=="5"
    assert keys["1977","1449"]["innings"]=="22"
    g=keys["1981","203"]
    assert g["date"]=="1981-04-24" and g["away_id"]=="18"
    assert sum(int(r["hr"]) for r in raw(RAW/"players_game_batting.csv") if (r["year"],r["league_id"],r["split_id"],r["game_id"],r["player_id"])==("1981","200","0","203","2955"))==1
    for y,g in (("1972","1"),("1977","1449"),("1980","9379")):
        with ZipFile(ARCHIVES/f"almanac_{y}.zip") as batch:
            a=keys[y,g]
            assert all(a[f] in batch.NameToInfo for f in ("box_source","log_source"))
    status=js(root/"evidence/player_status.json")
    roster={r["player_id"] for r in raw(RAW/"players_roster_status.csv")
            if r["is_active"]=="1" and r["league_id"]=="200" and r["player_id"] in ids and 1<=int(r["team_id"])<=24}
    assert roster=={p for p,r in status.items() if r["status"]=="Active ABL roster at capture"}
    assert sum(r["first"]=="1972" and r["pid"] in roster for r in directory)==169
    assert "169 players" in read(root/"ACCEPTANCE_TESTS.md")
    by_year=defaultdict(list)
    for f,body in corpus.items():
        m=re.fullmatch(r"80-almanac-(\d{4})-\d+\.md",f)
        if m:by_year[m[1]].append(body)
        elif f.startswith("96-1981-08-30-almanac-"):by_year["1981"].append(body)
    for y,docs in by_year.items():
        found=re.findall(r"^- (.+?)\. (Regular season|Postseason [^.]+)\. (\d+) innings\. Native game (\d+)\.$","\n".join(docs),re.M)
        expected={(f"{g['away']} {g['away_runs']}, {g['home']} {g['home_runs']}",g["innings"],g["native_game_id"]) for g in results if g["year"]==y}
        assert {(s,inn,gid) for s,_,inn,gid in found}==expected and len(found)==len(expected),y
    assert set(by_year)=={str(y) for y in range(1972,1982)}
    assert report["validated"]["preserved_notable_games"]==317
    return {"status":"passed","verified_documents":len(files),"verified_game_keys":len(keys),"verified_team_records":len(finals),
            "active_1972_players":169}

if __name__=="__main__":
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--output",type=Path,default=ROOT)
    arg.add_argument("--record",action="store_true",help="Write the local read-back receipt")
    args=arg.parse_args()
    result=run(args.output.resolve())
    if args.record:save(args.output/"evidence/read_back.json",result)
    print(result)

