"""Score only the three approved pilot clubs. All inputs come from the validated warehouse."""
import argparse
from bisect import bisect_left,bisect_right
from collections import Counter,defaultdict
import json
from pathlib import Path
import sqlite3
from statistics import mean
from foundation import PILOT, WEIGHTS, write_rows

NAMES=("cumulative","peak_greatness","longevity","impact","distinctions")
AWARD_POINTS={4:3,5:3,6:2,13:2,7:1,11:1,9:1}
POS={1:"P",2:"C",3:"1B",4:"2B",5:"3B",6:"SS",7:"LF",8:"CF",9:"RF",10:"DH"}
RECORDS=(("batting","hr"),("batting","h"),("batting","sb"),("pitching","k"),("pitching","s"))
OPTIONS=("primary","ra9","one_peak","low_work","high_work","without_october","without_best_season","relief_whip")


def percentile(sorted_values,value):
    if not sorted_values or sorted_values[0]==sorted_values[-1]:
        if not sorted_values or value==sorted_values[0]: return 50.
        return 100. if value>sorted_values[-1] else 0.
    return 100*(bisect_left(sorted_values,value)+bisect_right(sorted_values,value))/(2*len(sorted_values))


def shrink(pct,exposure,ref):
    return 50+(pct-50)*exposure/(exposure+ref)


def ops(b):
    denom=b["ab"]+b["bb"]+b["hp"]+b["sf"]
    if not denom or not b["ab"]:return None
    return (b["h"]+b["bb"]+b["hp"])/denom+(b["h"]+b["d"]+2*b["t"]+3*b["hr"])/b["ab"]


def lines(db,fam):
    result=defaultdict(dict)
    for r in db.execute("select * from "+fam+" order by year,team,pid,source_row"):
        k=(r["year"],r["team"],r["pid"])
        target=result[k].setdefault(r["kind"],Counter())
        for f in r.keys():
            if f not in ("year","team","pid","source_row","stint","kind"):
                if r[f] is None:raise ValueError(f"Unknown {fam}.{f} on {k}")
                target[f]+=r[f]
    return result


class Study:
    def __init__(self,db):
        self.b=lines(db,"batting");self.p=lines(db,"pitching")
        self.defense=defaultdict(dict)
        for r in db.execute("select * from fielding"):
            self.defense[r["year"],r["team"],r["pid"]][r["position"]]=dict(r)
        self.people={r["pid"]:r["name"] for r in db.execute("select * from person")}
        self.playoffs={(r["year"],r["team"]):r["playoffs"] for r in db.execute("select * from team")}
        self.awards=defaultdict(Counter)
        for r in db.execute("select * from award where finish=1"):
            if r["code"] in AWARD_POINTS:self.awards[r["year"],r["team"],r["pid"]][r["code"]]+=1
        self.events=Counter({(r[0],r[1],r[2]):r[3] for r in db.execute("select year,team,pid,count(*) from event group by year,team,pid")})
        self.keys=sorted(set(self.b)|set(self.p)|set(self.defense))

    def season_rows(self,end,option):
        rows=[]
        rates=defaultdict(list)
        for k in self.keys:
            y,t,pid=k
            if y>end:continue
            b=self.b.get(k,{}).get("regular",Counter());p=self.p.get(k,{}).get("regular",Counter())
            field=self.defense.get(k,{})
            pos=max(field,key=lambda pos:(field[pos]["ip"]*3+field[pos]["ipf"],-pos)) if field else 10
            workload_b=b["pa"]; workload_p=p["outs"]
            pitch_ref=300 if p["gs"]*2>=p["g"] and p["g"] else 120
            pitcher=workload_p>0 and workload_p/pitch_ref>workload_b/300
            role=("SP" if pitch_ref==300 else "RP") if pitcher else (POS[pos] if pos!=1 else "DH")
            exp,ref=(workload_p,pitch_ref) if pitcher else (workload_b,300)
            war=p["ra9war" if option=="ra9" else "war"] if pitcher else b["war"]
            rate=war*600/exp if exp else None
            if rate is not None:rates[y,role].append(rate)
            rows.append(dict(k=k,b=b,p=p,field=field,war=war,role=role,exp=exp,ref=ref,rate=rate,
                             has_regular="regular" in self.b.get(k,{}) or "regular" in self.p.get(k,{}) or bool(field)))
        for v in rates.values():v.sort()
        factor={"low_work":.75,"high_work":1.25}.get(option,1.)
        for r in rows:
            y,t,pid=r["k"];adjref=r["ref"]*factor
            pct=percentile(rates[y,r["role"]],r["rate"]) if r["rate"] is not None else None
            r["peak"]=shrink(pct,r["exp"],adjref) if pct is not None else None
            r["sustained"]=int(r["exp"]>=adjref and pct is not None and pct>50)
        return rows

    def prepare(self,end,option):
        rows=self.season_rows(end,option)
        byclub=defaultdict(list);leader=Counter()
        for r in rows:
            y,t,p=r["k"];byclub[t,p].append(r)
            for fam,f in RECORDS:
                leader[t,f]=max(leader[t,f],r["b" if fam=="batting" else "p"][f])
        data={}; pools=defaultdict(list)
        for (t,pid),seasons in byclub.items():
            batting=Counter();pitch=Counter();pb=Counter();pp=Counter();aw=Counter();positions=Counter();roles=Counter()
            events=0;records=set();zr=0.;qual=False; regyears=[]; yearwar=[];values=[];sustained=0
            for r in seasons:
                k=r["k"]; y=k[0]
                batting.update(r["b"]); pitch.update(r["p"])
                pb.update(self.b.get(k,{}).get("post",{}));pp.update(self.p.get(k,{}).get("post",{}))
                aw.update(self.awards[k]);events+=self.events[k]
                if r["has_regular"]:
                    regyears.append(y);yearwar.append((y,r["war"]))
                    roles[r["role"]]+=r["exp"]/r["ref"]
                    if r["peak"] is not None:values.append((r["peak"],y))
                qual|=bool(self.playoffs[y,t])
                sustained+=r["sustained"]
                for pos,line in r["field"].items():
                    positions[pos]+=line["ip"]*3+line["ipf"];zr+=line["zr"]
                for fam,f in RECORDS:
                    if leader[t,f]>0 and r["b" if fam=="batting" else "p"][f]==leader[t,f]:
                        records.add(f)
            peaks=sorted(values,reverse=True)[:1 if option=="one_peak" else 3]
            measures=[x for y,x in yearwar];value=sum(measures)
            if option=="without_best_season" and measures:value-=max(measures)
            role=roles.most_common(1)[0][0] if roles else ("RP" if pp["g"] else "BAT")
            # October peers are franchise careers with exposure in the same discipline.
            op= pp["outs"]>0 and pp["outs"]/15>pb["pa"]/20
            disc="pitch" if op else "bat"
            exp=pp["outs"] if op else pb["pa"]
            metric=(-3*(pp["bb"]+pp["ha"])/exp if option=="relief_whip" and role=="RP" else -27*pp["er"]/exp) if op else ops(pb)
            if option=="relief_whip" and op:disc="RP_whip" if role=="RP" else "pitch"
            if metric is not None:pools[disc].append(metric)
            pts=sum(AWARD_POINTS[a]*v for a,v in aw.items())+2*len(records)
            peak=mean(x for x,y in peaks) if peaks else None
            data[t,pid]=dict(team=t,pid=pid,name=self.people[pid],role=role,regular_seasons=len(regyears),years=",".join(map(str,regyears)),
                 raw_value=value,raw_peak=peak,sustained=sustained,events=events,distinction_points=pts,record_fields=",".join(sorted(records)),
                 honors=",".join(f"{a}x{aw[a]}" for a in sorted(aw)),peak_years=",".join(str(y) for x,y in peaks),
                 yearly_war=",".join(f"{y}={w:.4f}" for y,w in yearwar),pa=batting["pa"],ab=batting["ab"],hits=batting["h"],hr=batting["hr"],
                 rbi=batting["rbi"],sb=batting["sb"],outs=pitch["outs"],gs=pitch["gs"],wins=pitch["w"],losses=pitch["l"],
                 saves=pitch["s"],strikeouts=pitch["k"],earned_runs=pitch["er"],post_pa=pb["pa"],post_h=pb["h"],post_hr=pb["hr"],
                 post_outs=pp["outs"],post_er=pp["er"],post_k=pp["k"],post_saves=pp["s"],post_wins=pp["w"],post_metric=metric,
                 post_disc=disc,post_exp=exp,post_ref=15 if op else 20,october_status="observed" if exp else
                 ("club qualified, no scored appearance" if qual else "no completed club postseason opportunity"),
                 position=POS[positions.most_common(1)[0][0]] if positions else "",field_outs=sum(positions.values()),zr=zr if positions else None)
        for v in pools.values():v.sort()
        return data,pools

    def score(self,end,option="primary",anchors=None):
        data,post_pools=self.prepare(end,option)
        peers=defaultdict(list)
        for (t,p),r in data.items():
            for a in ("raw_value","sustained","events","distinction_points"):peers[t,a].append(r[a])
        for v in peers.values():v.sort()
        if anchors is not None:peers,post_pools=anchors
        for (t,p),r in data.items():
            val=lambda a:percentile(peers[t,a],r[a])
            october=50.
            if r["post_metric"] is not None:
                october=shrink(percentile(post_pools[r["post_disc"]],r["post_metric"]),r["post_exp"],r["post_ref"])
            r["october"]=october
            r["cumulative"]=val("raw_value")
            r["peak_greatness"]=r["raw_peak"]
            r["longevity"]=val("sustained")
            r["impact"]=val("events") if option=="without_october" else (val("events")+october)/2
            r["distinctions"]=val("distinction_points")
            r["evidence_status"]="peak unavailable" if r["peak_greatness"] is None else "scored"
            if end==1981 and t in (19,23) and self.b.get((1981,t,p),{}).get("regular",{}).get("pa",0)>0:
                r["evidence_status"]+="; current team AB provisional"
            for model,weights in WEIGHTS.items():
                known=sum(w for w,a in zip(weights,NAMES) if r[a] is not None)
                lo=sum(w*r[a]/100 for w,a in zip(weights,NAMES) if r[a] is not None)
                r[model+"_lo"]=lo;r[model+"_hi"]=lo+(100-known)
                r[model+"_available"]=100*lo/known
                r[model]=lo+(100-known)*.5
        for t in PILOT:
            club=[r for (tid,p),r in data.items() if tid==t]
            for model in WEIGHTS:
                ordered=sorted(club,key=lambda r:(-r[model],-r["raw_value"],r["pid"]))
                for ix,r in enumerate(ordered,1):r[model+"_rank"]=ix
            for r in club:r["top_four_models"]=sum(r[m+"_rank"]<=4 for m in WEIGHTS)
        return [r for (t,p),r in data.items() if t in PILOT],(peers,post_pools)


def run(dest):
    with sqlite3.connect((dest/"history.sqlite").resolve().as_uri()+"?mode=ro",uri=True) as db:
        db.row_factory=sqlite3.Row
        study=Study(db)
        baseline,anchors=study.score(1980)
        extension,_=study.score(1981)
        frozen,_=study.score(1981,anchors=anchors)
        for name,results in (("foundation_1980",baseline),("extension_1981-08-30",extension),("extension_1981-08-30_frozen",frozen)):
            write_rows(dest/(name+"_boards.csv"),sorted(results,key=lambda r:(r["team"],r["balanced_rank"])))
        variants=[]
        for opt in OPTIONS[1:]:
            records,_=study.score(1980,opt)
            variants.extend(dict(test=opt,team=r["team"],pid=r["pid"],name=r["name"],rank=r["balanced_rank"],score=round(r["balanced"],5)) for r in records)
        write_rows(dest/"foundation_stress_tests.csv",variants)


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("destination",type=Path);run(ap.parse_args().destination)

