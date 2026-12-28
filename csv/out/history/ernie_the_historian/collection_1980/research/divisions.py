"""Run the frozen scoring functions in division batches with independently resumable checkpoints."""
from common import *
def run():
    sha=protected()
    path=ROOT/"progress.json"
    state=js(path) if path.exists() else dict(method="edition_v2 / 2.0",method_manifest_sha256=sha,foundation="1972-1980",extension="1981-08-30",batches={})
    assert state["method_manifest_sha256"]==sha
    with connect() as db:
        for key,clubs in groups(db).items():
            folder=ROOT/"boards"/key
            if key in state["batches"]:
                assert all(digest(folder/n)==h for n,h in state["batches"][key]["hashes"].items())
                continue
            start=perf_counter()
            batch(clubs,folder)
            for n,end in (("foundation",1980),("extension",1981),("frozen",1981)):
                rows=read(folder/(n+".csv"))
                eligible={(t,p) for t,p in db.execute("select distinct team,pid from participation where year<=?",(end,)) if t in clubs}
                assert {(int(r["team"]),int(r["pid"])) for r in rows}==eligible and len(rows)==len(eligible)
                for t in clubs:
                    club=[r for r in rows if int(r["team"])==t]
                    for m in MODELS:
                        ranked=sorted(club,key=lambda r:(-float(r[m]),-float(r["raw_value"]),int(r["pid"])))
                        assert [int(r[m+"_rank"]) for r in ranked]==list(range(1,len(club)+1))
                old={(r["team"],r["pid"]):r for r in read(ED/"gate"/(n+".csv"))}
                for r in rows:
                    if int(r["team"]) in (12,22,23):assert r==old[r["team"],r["pid"]]
            state["batches"][key]=dict(clubs=clubs,seconds=round(perf_counter()-start,3),hashes={p.name:digest(p) for p in sorted(folder.glob("*.csv"))},status="validated")
            state["pending_divisions"]=[d for d in groups(db) if d not in state["batches"]]
            save(path,state);print(key,"validated",flush=True)
if __name__=="__main__":run()

