"""Second calculation from official season stints, verified game evidence and dated award pages."""
import csv
import json
import math
from collections import Counter,defaultdict
from statistics import mean, median
from zipfile import ZipFile
from events import ARCHIVES, DATA, PILOT, ROOT, connect, save
from foundation import write_rows

MODELS=dict(balanced=(35,25,15,15,10),greatness=(45,35,10,5,5),legacy=(25,20,25,20,10),peak=(25,45,10,10,10))
CATS="cumulative peak_greatness longevity impact distinctions".split()
def read(path):
    with path.open(encoding="utf8") as f:return list(csv.DictReader(f))
def close(a,b,tol=1.e-8):
    assert abs(float(a)-float(b))<tol,(a,b)
def pct(v,x):
    if min(v)==max(v):return 50 if x==v[0] else 100*int(x>v[0])
    return 100*sum(1 if a<x else .5 if a==x else 0 for a in v)/len(v)
def prior(db):
    role={}; jobs=defaultdict(list);zones=defaultdict(list);seasons=defaultdict(list)
    pos_names="NA P C 1B 2B 3B SS LF CF RF DH".split()
    opp={}
    for y in range(1972,1982):
        packet=json.loads((DATA/f"games_{y}.json").read_text(encoding="utf8"))
        for t,p,j,g,n in packet["counts"]:opp[y,t,p,j]=g,n
    sql="""with k as (select distinct year,team,pid from participation),
    b as (select year,team,pid,sum(pa) pa from batting where kind='regular' group by 1,2,3),
    p as (select year,team,pid,sum(outs) o,sum(gs) gs,sum(g) g from pitching where kind='regular' group by 1,2,3),
    f as (select *,row_number() over(partition by year,team,pid order by 3*ip+ipf desc,position) n from fielding)
    select k.year,k.team,k.pid,coalesce(pa,0),coalesce(o,0),coalesce(p.gs,0),coalesce(p.g,0),coalesce(position,10),coalesce(3*ip+ipf,0),zr
    from k left join b using(year,team,pid) left join p using(year,team,pid) left join f on f.year=k.year and f.team=k.team and f.pid=k.pid and f.n=1"""
    for y,t,p,pa,o,gs,apps,pos,fo,z in db.execute(sql):
        sp=apps>0 and 2*gs>=apps
        pitching=o>0 and o*300>pa*(300 if sp else 120)
        name=("SP" if sp else "RP") if pitching else pos_names[10 if pos==1 else pos]
        j=("S" if sp else "R") if pitching else "B"
        g,n=opp.get((y,t,p,j),(0,0))
        zr=z*2700/fo if fo>=600 and not pitching and 2<=pos<=9 else None
        if zr is not None:zones[y,name].append(zr)
        if g:jobs[y,name].append(n/g)
        seasons[t,p].append((y,name,g,n,{"S":12,"R":20,"B":40}[j],zr,fo))
    agg={}
    for end in (1980,1981):
        for k,rows in seasons.items():
            group=[r for r in rows if r[0]<=end]
            if not group:continue
            a=[];b=[]
            for y,name,g,n,ref,zr,fo in group:
                if g:a.append(((pct(jobs[y,name],n/g)*g+50*ref)/(g+ref),min(g,ref)/ref))
                if zr is not None:b.append(((pct(zones[y,name],zr)*fo+50*1800)/(fo+1800),min(fo,1800)/1800))
            weighted=lambda arr: sum(x*w for x,w in arr)/sum(w for x,w in arr)
            agg[end,*k]=(weighted(a) if a else 50,weighted(b) if b else None,sum(r[2] for r in group),sum(r[3] for r in group))
    return agg

def honors(db):
    checked={r["source_row"]:r for r in read(PILOT/"evidence/award_code_checks.csv") if r["code"]=="15"}
    h=defaultdict(list);gaps=[]
    for y in range(1972,1981):
        with ZipFile(ARCHIVES/f"almanac_{y}.zip") as z:
            for r in db.execute("select * from award where code=15 and finish=1 and year=?",(y,)):
                v=checked[str(r["source_row"])]
                if v["individual_check"]!="matched":gaps.append(r["source_row"]);continue
                assert (r["day"],r["team"],r["pid"])==(v["day"],int(v["team"]),int(v["pid"]))
                page=z.read(v["member"]).decode("utf8")
                month,day=map(int,r["day"].split("-")[1:])
                import re
                entries=[item for item in re.findall(r"<tr\b[^>]*>.*?</tr>",page,re.S|re.I) if v["entry"] in item and f"{month:02}/{day:02}/{y}" in item]
                assert entries,(r["source_row"],v["entry"])
                pts=1 if "Division" in v["entry"] else 2 if "Conference" in v["entry"] else 3
                h[r["team"],r["pid"]].append((pts,r["source_row"]))
    assert len(checked)==63 and len(gaps)==1
    return h,gaps

def independent_whip(db):
    # Pool all careers that use pitching in October. The alternative forms a separate reliever peer group.
    from scoring import Amendment
    study=Amendment(db)
    baseline,_=study.study.prepare(1980,"primary")
    metrics=defaultdict(list);used={}
    for k,r in baseline.items():
        if r["post_metric"] is None:continue
        disc=r["post_disc"];metric=r["post_metric"]
        if disc=="pitch" and r["role"]=="RP":
            bb,ha=db.execute("select sum(bb),sum(ha) from pitching where kind='post' and team=? and pid=? and year<=1980",k).fetchone()
            metric=-3*(ha+bb)/r["post_exp"];disc="relief"
        used[k]=disc,metric,r["post_exp"],r["post_ref"];metrics[disc].append(metric)
    return {k:(pct(metrics[d],m)*e+50*f)/(e+f) for k,(d,m,e,f) in used.items()}

def run():
    with connect() as db:
        context=prior(db);h,gaps=honors(db);whip=independent_whip(db)
    deltas=[];fair=[];snap={};base=None
    gate=ROOT/"gate"
    for out,src,end in (("foundation","foundation_1980",1980),("extension","extension_1981-08-30",1981),("frozen","extension_1981-08-30_frozen",1981)):
        rows=read(gate/(out+".csv"));snap[out]=len(rows)
        old={(int(r["team"]),int(r["pid"])):r for r in read(PILOT/"data"/(src+"_boards.csv"))}
        assert len(rows)==len(old)==len({(r["team"],r["pid"]) for r in rows})
        for r in rows:
            k=int(r["team"]),int(r["pid"]);v=old[k]
            game,z,g,n=context[end,*k]
            close(r["rarity"],game)
            if z is None:assert r["zone_context"]==""
            else:close(r["zone_context"],z)
            assert (int(r["role_games"]),int(r["exceptional_games"]))==(g,n)
            value=sum(points for points,i in h[k])
            assert set(filter(None,r["series_source_rows"].split(",")))=={str(i) for points,i in h[k]}
            regular=(4*game+z)/5 if z is not None else game
            octb=float(v["october"]);credit=min(value/6,1)*.35*(100-octb)
            for f,target in (("october",octb),("series_value",value),("october_credit",credit),("regular_impact",regular),("impact",(regular+octb+credit)/2)):
                close(r[f],target)
            for f in set(CATS)-{"impact"}:assert r[f]==v[f]
            for model,w in MODELS.items():
                lo=sum(float(r[c])*i/100 for c,i in zip(CATS,w) if r[c])
                missing=sum(i for c,i in zip(CATS,w) if not r[c])
                for suffix,target in (("",lo+missing/2),("_lo",lo),("_hi",lo+missing),("_available",lo/(1-missing/100))):
                    close(r[model+suffix],target)
            deltas.append(dict(scope=out,team=k[0],pid=k[1],name=r["name"],old_score=v["balanced"],new_score=r["balanced"],
                         **{m+"_rank_change":int(v[m+"_rank"])-int(r[m+"_rank"]) for m in MODELS},
                         old_balanced_rank=v["balanced_rank"],new_balanced_rank=r["balanced_rank"],old_votes=v["top_four_models"],new_votes=r["top_four_models"]))
        for t in ("12","22","23"):
            club=[r for r in rows if r["team"]==t]
            for m in MODELS:
                ranked=sorted(club,key=lambda r:(-float(r[m]),-float(r["raw_value"]),int(r["pid"])))
                assert [int(r[m+"_rank"]) for r in ranked]==list(range(1,len(club)+1))
            for r in club:assert int(r["top_four_models"])==sum(int(r[m+"_rank"])<=4 for m in MODELS)
            if out=="foundation":
                for col in ("role","october_status"):
                    for val in sorted({r[col] for r in club}):
                        group=[r for r in club if r[col]==val]
                        fair.append(dict(team=t,group=col,value=val,candidates=len(group),role_games=sum(int(r["role_games"]) for r in group),
                        regular_median=median(float(r["regular_impact"]) for r in group),october_median=median(float(r["october"]) for r in group),
                        impact_median=median(float(r["impact"]) for r in group),top_four=sum(int(r["balanced_rank"])<=4 for r in group)))
        if out=="foundation":base={(r["team"],r["pid"]):r for r in rows};baseold=old
    oldstress={(r["test"],r["team"],r["pid"]):r for r in read(PILOT/"data/foundation_stress_tests.csv")}
    stress=read(gate/"stress.csv")
    stress_groups=defaultdict(list)
    for s in stress:
        opt,t,p=s["test"],s["team"],s["pid"];r=base[t,p];k=int(t),int(p);v=baseold[k]
        oldoct=float(v["october"])
        oldreg=2*float(v["impact"])-oldoct
        octb=whip.get(k,50) if opt=="relief_whip" else oldoct
        reg=float(r["rarity"] if opt=="no_field" else r["regular_impact"])
        if opt=="old_events":reg=oldreg
        strength={"no_mvp":0,"half_mvp":.175,"double_mvp":.7}.get(opt,.35)
        credit=min(6,int(r["series_value"]))/6*strength*(100-octb)
        newimpact=reg if opt=="without_october" else (reg+octb+credit)/2
        oldimpact=oldreg if opt=="without_october" else (oldreg+octb)/2
        anchor=float(oldstress[opt,t,p]["score"]) if (opt,t,p) in oldstress else float(v["balanced"])
        close(s["balanced"],anchor+.15*(newimpact-oldimpact),.000006)
        stress_groups[opt,t].append(s)
    for group in stress_groups.values():
        ranked=sorted(group,key=lambda r:(-float(r["balanced"]),-float(r["raw_value"]),int(r["pid"])))
        assert [int(r["rank"]) for r in ranked]==list(range(1,len(group)+1))
    assert len(stress)==12*len(base)
    write_rows(gate/"candidate_changes.csv",deltas)
    write_rows(gate/"fairness.csv",fair)
    summary=dict(scopes=snap,weighted_model_rows=4*sum(snap.values()),balanced_stress_rows=len(stress),
                 series_awards_verified=sum(len(group) for group in h.values()),series_awards_unconfirmed=gaps,
                 philadelphia_october_neutral=all(float(r["october"])==50 and float(r["october_credit"])==0 for r in base.values() if r["team"]=="22"),
                 missing_peak=[dict(team=r["team"],pid=r["pid"],upper=float(r["balanced_hi"]),club_cut=min(float(z["balanced"]) for z in base.values() if z["team"]==r["team"] and int(z["balanced_rank"])<=4)) for r in base.values() if not r["peak_greatness"]])
    assert summary["philadelphia_october_neutral"] and all(r["upper"]<r["club_cut"] for r in summary["missing_peak"])
    save(DATA/"score_validation.json",summary)
if __name__=="__main__":run()

