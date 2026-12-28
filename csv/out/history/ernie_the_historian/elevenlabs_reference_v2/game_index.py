"""Read native games to build record and milestone evidence, with a source-bound cache."""
from collections import Counter, defaultdict
import gzip
from zipfile import ZipFile
from reference_common import *
from gamebook import lines as native_lines

BAT_KEYS=("ab","h","rbi","d","t","hr","tb")
PIT_KEYS=("outs","ha","r","er","bb","k","s","ir","irs","cg","w")
TARGETS={"h":(500,1000,1500,2000),"hr":(100,200,250,300,400,500),"rbi":(500,750,1000),
         "d":(200,300,400),"sb":(100,200,300,400,500),"w":(50,100,125,150,200),
         "s":(50,100,150,200,250,300),"k":(500,1000,1500,2000,2500),"outs":(3000,6000,9000)}
FIELDS={"B":("h","hr","rbi","d","sb"),"P":("w","s","k","outs")}
EVENT_FORMAT={"B":BAT_KEYS+("sb",),"P":PIT_KEYS}
VERSION=1

def past_game(blob,g):
    clubs=[g["away"],g["home"]]
    boxes=list(BLOCK.finditer(blob))
    extras={}
    for i,m in enumerate(boxes):
        if i<2:
            for p,v in get_detail(m[1],b"SB").items():extras[clubs[i],p,"B"]=v[0]
        else:
            for row in m.group().split(b"</table>",1)[0].split(b"</tr>"):
                match=re.search(rb'players/player_(\d+)\.html[^>]*>[^<]*</a>([^<]*)',row)
                if match and re.search(rb'\bW\s*\(',match[2]):extras[clubs[i%2],int(match[1]),"P"]=1
    for t,p,j,v in native(blob,clubs):
        job="B" if j=="B" else "P"
        yield t,p,j,[*v,extras.get((t,p,job),0)]

def current_games(ids):
    details=defaultdict(list)
    for job,file,split in (("B","players_game_batting","0"),("P","players_game_pitching_stats","1")):
        for r in raw(RAW/(file+".csv")):
            gid=int(r["game_id"])
            if gid not in ids or (r["year"],r["league_id"],r["split_id"])!=("1981","200",split):continue
            if job=="B":
                v=[int(r[k]) for k in BAT_KEYS[:-1]]
                v.extend([v[1]+v[3]+2*v[4]+3*v[5],int(r["sb"])])
            else:v=[int(r[k]) for k in PIT_KEYS]
            details[gid].append((int(r["team_id"]),int(r["player_id"]),job if job=="B" else "S" if int(r["gs"]) else "R",v))
    return details

def collect(db,out,sig):
    key={"version":VERSION,"code":sha(Path(__file__)), "evidence":sig}
    cache=out/"game_evidence.json.gz"
    if cache.exists():
        with gzip.open(cache,"rt",encoding="utf8") as f:x=json.load(f)
        if x.get("signature")==key:return x
    matches=defaultdict(list)
    series=js(COL/"evidence/series.json")
    for s in series:
        for i,gid in enumerate(s["ids"],1):
            assert (s["year"],gid) not in matches
            matches[s["year"],gid]=[s["round"],i]
    source_games={int(r["game_id"]):r for r in raw(RAW/"games.csv") if r["league_id"]=="200" and r["game_type"]=="0" and r["played"]=="1" and r["date"].startswith("1981") and iso(r["date"])<=CUTOFF}
    declared_score=defaultdict(Counter)
    inning_score=defaultdict(Counter)
    latest_logs={int(r["game_id"]) for r in raw(RAW/"game_logs.csv") if int(r["game_id"]) in source_games}
    assert latest_logs==set(source_games)
    for r in raw(RAW/"games_score.csv"):
        gid=int(r["game_id"])
        if gid in source_games:
            side,inning,runs=int(r["team"]),int(r["inning"]),int(r["score"])
            declared_score[gid][side]+=runs
            inning_score[gid][inning,side]+=runs
    assert set(declared_score)==set(source_games)
    today=current_games(source_games)
    rows=[]; peak={}; totals=defaultdict(Counter); crossing=defaultdict(list); last={}; metrics=defaultdict(Counter)
    same_day=defaultdict(list)
    for y in range(1972,1982):
        regular_and_post=list(db.execute("select * from game where year=? and kind in ('regular','post') order by day,gid",(y,)))
        z=ZipFile(ARCHIVES/f"almanac_{y}.zip") if y<1981 else None
        for g in regular_and_post:
            row=dict(g);gid=g["gid"];kind=g["kind"];d=g["day"]
            if z:
                blob=z.read(g["source"]); ls=native_lines(blob,g)
                log=f"almanac_{y}/game_logs/log_{gid}.html";assert log in z.NameToInfo
                line_count=ls["innings"]; performances=past_game(blob,g)
                row.update(log=log,innings=line_count,deficit=ls["deficit"])
            else:
                m=source_games[gid]; assert (declared_score[gid][0],declared_score[gid][1])==(g["ar"],g["hr"])
                assert gid in today
                totals_by_side=[0,0]
                win_side=0 if g["ar"]>g["hr"] else 1
                deficit=0
                for (_,side),runs in sorted(inning_score[gid].items()):
                    totals_by_side[side]+=runs
                    deficit=max(deficit,totals_by_side[1-win_side]-totals_by_side[win_side])
                row.update(log="csv/ootp_csv/game_logs.csv",innings=int(m["innings"]),deficit=deficit)
                performances=today[gid]
            row["round"],row["series_game"]=matches.get((y,gid),["",0])
            rows.append(row)
            winner=g["away"] if g["ar"]>g["hr"] else g["home"]
            def record(label,value,t=winner,pid=0):
                for scope in ("1980","1981") if y<1981 else ("1981",):
                    k=(scope,kind,label)
                    fact=[y,gid,t,pid,d]
                    highest,leaders=peak.get(k,(-1,[]))
                    if value>highest:peak[k]=(value,[fact])
                    elif value==highest and fact not in leaders:leaders.append(fact)
            record("Game innings",row["innings"])
            if row["deficit"] is not None:record("Winning comeback deficit",row["deficit"])
            for t,v in ((g["away"],g["ar"]),(g["home"],g["hr"])):
                record("Team runs in a game",v,t)
            record("Combined runs in a game",g["ar"]+g["hr"])
            for team,pid,job,v in performances:
                label="B" if job=="B" else "P"
                vals=dict(zip(EVENT_FORMAT[label],v,strict=True))
                k=y,kind,team,pid,label
                totals[k].update(vals)
                final=[d,y,gid,team,kind]
                if not same_day[pid] or same_day[pid][0][0]!=d:same_day[pid].clear()
                if final not in same_day[pid]:same_day[pid].append(final)
                last[pid]=final
                for field in FIELDS[label]:
                    if vals[field]:crossing[kind,label,field,pid].append([d,y,gid,team,vals[field]])
                for field,title in (("h","Hits"),("hr","Home runs"),("rbi","RBI"),("tb","Total bases"),("d","Doubles"),("t","Triples"),("sb","Stolen bases")) if job=="B" else (("k","Pitching strikeouts"),("outs","Pitching outs")):
                    record(title,vals[field],team,pid)
                if job=="S":
                    o=vals["outs"];gs=50+o+2*max(0,o//3-4)+vals["k"]-2*vals["ha"]-2*vals["er"]-2*vals["r"]-vals["bb"]
                    record("Classic Game Score",gs,team,pid)
        if z:z.close()
        print("Reconciled game inputs",y,len(regular_and_post),flush=True)
    mismatches=defaultdict(list)
    for fam,job in (("batting","B"),("pitching","P")):
        fields=FIELDS[job]
        for r in db.execute("select year,kind,team,pid,"+",".join(f"sum({f}) {f}" for f in fields)+f" from {fam} group by year,kind,team,pid"):
            k=r["year"],r["kind"],r["team"],r["pid"],job
            for f in fields:
                metrics[r["year"],r["kind"],job][f]+=r[f]
                if r[f]!=totals[k][f]:mismatches[f].append([*k,r[f],totals[k][f]])
    if mismatches:
        save(out/"game_reconciliation_exceptions.json",mismatches)
        print("Unreconciled game metrics", {k:len(v) for k,v in mismatches.items()},flush=True)
    assert not (set(mismatches)-{"sb"}),{k:v[:2] for k,v in mismatches.items()}
    # A field with mismatches has no exhaustive game-based records or exact dates.
    names={"sb":"Stolen bases"}
    x=dict(signature=key,games=rows,best=[[list(k),v] for k,v in sorted(peak.items()) if k[2] not in {names[f] for f in mismatches}],
           events=[[list(k),v] for k,v in sorted(crossing.items()) if k[2] not in mismatches],last={str(p):v for p,v in last.items()},
           alternate_last={str(p):rows for p,rows in same_day.items() if len(rows)>1},exceptions={k:len(v) for k,v in mismatches.items()})
    cache.write_bytes(gzip.compress(json.dumps(x,ensure_ascii=False,separators=(",",":")).encode("utf8"),mtime=0))
    return x

