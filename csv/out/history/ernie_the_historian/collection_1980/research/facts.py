"""Build dated cross-references, standings checkpoints and discovery leads without active-roster filters."""
from common import *
from gamebook import get_series
def run():
    B=load_boards("foundation");E=load_boards("extension")
    with connect() as db:
        people={p:(n,r) for p,n,r in db.execute("select * from person")}
        teams={r["team"]:cityname(r["name"]) for r in db.execute("select * from team where year=1980")}
        abbrev={t:a for t,a in db.execute("select team,abbr from team where year=1980")}
        allteams=list(map(dict,db.execute("select * from team order by year,team")))
        games={(g["year"],g["gid"]):dict(g) for g in db.execute("select * from game where kind in ('regular','post') order by day,gid")}
        years=defaultdict(lambda:defaultdict(set))
        for y,t,p in db.execute("select distinct year,team,pid from participation order by year,team,pid"):years[p][y].add(t)
        ranks={(t,int(r["pid"])):r for t,rs in B.items() for r in rs}
        dirrows=[];catalog=[];ids=set()
        def entry(key,kind,y,clubs,pids,gid,fact,why,source,question,use,priority,confidence="verified"):
            assert key not in ids,key
            ids.add(key)
            catalog.append(dict(id=key,kind=kind,period=y,clubs="|".join(map(str,clubs)),players="|".join(map(str,pids)),game=gid,
                fact=fact,significance=why,evidence=source,remaining_question=question,application=use,priority=priority,status=confidence))
        entry("inaugural-7142","unusual career","1980-10-27",[23],[7142],9379,"Ernesto Marroquin recorded seven scoreless outs for Houston before his regular-season ABL debut.","The only player in the foundation found exclusively in October.","pilot_v1/dossiers/marroquin_transactions.json; almanac_1980/game_logs/log_9379.html","The basis of his postseason eligibility remains open.","Feature and Grand Series broadcast",1)
        for pid in sorted(years):
            oldyears=[y for y in years[pid] if y<=1980]
            if not oldyears:continue
            clubs=sorted(set.union(*(years[pid][y] for y in oldyears)))
            dirrows.append(dict(pid=pid,name=people[pid][0],first=min(oldyears),last=max(oldyears),club_ids="|".join(map(str,clubs)),
                club_names=" | ".join(teams[t] for t in clubs),seasons="; ".join(f"{y} "+"/".join(abbrev[t] for t in sorted(years[pid][y])) for y in sorted(oldyears)),
                retired_at_capture=people[pid][1],regular_or_post_clubs_1981=" | ".join(teams[t] for t in sorted(years[pid].get(1981,())))))
        (ROOT/"catalog").mkdir(exist_ok=True);write_rows(ROOT/"catalog/players.csv",dirrows)
        player_map={r["pid"]:r for r in dirrows}
        teamfacts={};trade_rows=[];postrows=[]
        for m in db.execute("select * from movement where day<'1981' order by day,source_row"):
            text=m["description"];a,b=m["team0"],m["team1"]
            markers=list(re.finditer(r"<[^<>]+:team#(\d+)>",text))
            refs=[]
            for tok in re.finditer(r"<([^<>]+):player#(\d+)>",text):
                p=int(tok[2]);dest=(b if len(markers)<2 or tok.start()<markers[1].start() else a)
                if len(markers)<1 or int(markers[0][1])!=a:continue
                if len(markers)>=2 and int(markers[1][1])!=b:continue
                refs.append([p,dest]); assert p in people
            fact=re.sub(r"<([^<>]+):(?:team|player)#\d+>",r"\1",text)
            trade_rows.append(dict(row=m["source_row"],day=m["day"],a=a,b=b,visible=refs,summary=text))
            if refs:
                names=", ".join(people[p][0]+" to "+abbrev[t] for p,t in refs)
                entry("trade-"+str(m["source_row"]),"trade",m["day"],[a,b],[p for p,t in refs],"",names+".","Identified parties in the surviving transaction line.",f"trade_history.csv data row {m['source_row']}","The export can truncate the return. Check team pages for the full package.","Transaction anniversary",3)
        for t,rs in sorted(B.items()):
            high=max(rs,key=lambda r:float(r["raw_value"]))
            group=defaultdict(list)
            for r in rs:
                pid=int(r["pid"]);player=player_map[pid]
                if not r["years"]:continue
                if player["last"]<1980:group["early departure"].append(r)
                if people[pid][1]:group["retired at capture"].append(r)
                if r["regular_seasons"]=="1":group["one club season"].append(r)
                if r["role"]=="RP":group["relief specialist"].append(r)
                if not r["honors"]:group["no scored individual honor"].append(r)
                if r["october_status"]=="no completed club postseason opportunity":group["no October opportunity"].append(r)
                if re.search(r"(?:^|,)7x",r["honors"]):group["fielding honors"].append(r)
                if int(r["series_value"]):group["October honor"].append(r)
            leads={}
            for lens,eligible in group.items():
                candidates=sorted(eligible,key=lambda r:(-float(r["raw_value"]),int(r["pid"])))
                if lens=="fielding honors":
                    candidates=sorted(eligible,key=lambda r:(-int(re.search(r"(?:^|,)7x(\d+)",r["honors"])[1]),-float(r["raw_value"]),int(r["pid"])))
                for order,r in enumerate(candidates[:3],1):
                    pid=int(r["pid"]);fact=f"{r['name']} produced {float(r['raw_value']):.2f} primary-job WAR for {teams[t]} across {r['regular_seasons']} regular seasons."
                    if lens=="fielding honors":fact+=f" Golden Gloves: {re.search(r'7x([0-9]+)',r['honors'])[1]}."
                    entry(f"player-{t}-{pid}-{lens.replace(' ','-')}",lens,r["years"],[t],[pid],"",fact,
                        f"Ranks {order} in the club's {lens} search, using "+("Gloves, then WAR." if lens=="fielding honors" else "franchise value."),
                        f"history.sqlite participation/person; frozen foundation board team={t} pid={pid}","Which individual games best explain the career?","Player introduction or beat-writer background",2)
                leads[lens]=[int(r["pid"]) for r in candidates[:3]]
            movements=[]
            for row in trade_rows:
                for pid,dest in row["visible"]:
                    if dest!=t or (t,pid) not in ranks:continue
                    rr=ranks[t,pid]
                    later=[(int(v.split("=")[0]),float(v.split("=")[1])) for v in rr["yearly_war"].split(",") if v]
                    val=sum(w for y,w in later if y>int(row["day"][:4]))
                    if val>0:movements.append((val,row["row"],pid,row["day"],row["b"] if row["a"]==t else row["a"]))
            gains=sorted(movements,reverse=True)
            peaks=[]
            for fam,stats in (("batting",["war","h","hr","sb"]),("pitching",["war","k","s"])):
                for stat in stats:
                    hits=db.execute(f"select year,pid,sum({stat}) value from {fam} where kind='regular' and team=? and year<=1980 group by year,pid order by value desc,year,pid",(t,)).fetchall()
                    best=hits[0][2]
                    peaks.append(dict(family=fam,stat=stat,value=best,holders=[[r[0],r[1]] for r in hits if r[2]==best]))
            current=[]
            for rec in peaks:
                if rec["stat"]=="war" or not rec["value"]:continue
                fam=rec["family"];stat=rec["stat"]
                curr=db.execute(f"select pid,sum({stat}) v from {fam} where kind='regular' and team=? and year=1981 group by pid order by v desc,pid limit 1",(t,)).fetchone()
                current.append(dict(pid=curr[0],value=curr[1],stat=stat,mark=rec["value"],holders=rec["holders"]))
            teamfacts[t]=dict(leads=leads,trade=gains[0] if gains else None,records=peaks,current=sorted(current,key=lambda x:-x["value"]/x["mark"]))
        save(ROOT/"evidence/club_facts.json",teamfacts)
        checkpoints={};counts=Counter()
        for y in range(1972,1981):
            year=js(ROOT/f"evidence/games/{y}.json")
            for s in year["series"]:
                gid=s["ids"][-1];g=games[y,gid];info={**s,"year":y,"gid":gid};postrows.append(info)
                entry(f"series-{y}-{gid}","postseason series",s["end"],[s["winner"],s["loser"]],[],gid,
                       f"{teams[s['winner']]} defeated {teams[s['loser']]} {s['w']}-{s['l']} in the {s['round']}.","The last game decided advancement or the championship.",g["source"],"Which earlier game changed the series?","October retrospective",1 if s["round"]=="Grand Series" else 2)
            events=js(ED/f"evidence/games_{y}.json")
            for gid,t,p,j,v,tags in events["events"]:
                g=games[y,gid]
                special=("cycle" in tags or "complete no-hitter" in tags or (j=="B" and (v[1]>=6 or v[2]>=7 or v[5]>=3 or v[6]>=13)) or
                         (j=="S" and v[5]>=15) or (j=="R" and (v[0]>=15 or (v[7]>=3 and v[0]>=5))) or (g["kind"]=="post" and len(tags)>=2))
                if not special:continue
                if j=="B":detail=f"{v[1]} hits, {v[5]} HR, {v[2]} RBI and {v[6]} total bases"
                else:detail=f"{ip(v[0])} innings, {v[1]} hits, {v[2]} runs, {v[5]} strikeouts, {v[7]} inherited and {v[8]} scored"
                entry(f"performance-{y}-{gid}-{t}-{p}-{j}","game performance",g["day"],[t],[p],gid,
                    f"{people[p][0]} for {teams[t]}: {detail}."," / ".join(tags)+" in "+g["kind"]+" play.",g["source"],"What was the score when the performance became decisive?","Game anniversary",1 if "cycle" in tags or "complete no-hitter" in tags else 2)
            for label,(v,gids) in year["leaders"].items():
                for gid in gids:
                    g=games[y,gid]
                    entry(f"extreme-{y}-{gid}-{label.split()[0]}",label,g["day"],[g["away"],g["home"]],[],gid,f"{teams[g['away']]} {g['ar']}, {teams[g['home']]} {g['hr']}. Season maximum: {v} "+("innings." if "longest" in label else "runs behind for the eventual winner."),
                        "Every regular-season line score compared, including ties for the extreme.",g["source"],"Which inning best explains the result?","Historical game broadcast",1)
            sums=defaultdict(lambda:[0,0]);bydate=defaultdict(list)
            for (gy,gid),g in games.items():
                if gy==y and g["kind"]=="regular":bydate[g["day"]].append(g)
            for d in sorted(bydate):
                for g in bydate[d]:
                    w,l=(g["away"],g["home"]) if g["ar"]>g["hr"] else (g["home"],g["away"])
                    sums[w][0]+=1;sums[l][1]+=1
                if d in (max(k for k in bydate if k<=f"{y}-06-30"),max(k for k in bydate if k<=f"{y}-08-31"),max(bydate)):
                    checkpoints[d]={str(t):list(wl) for t,wl in sums.items()}
            for r in allteams:
                if r["year"]==y:assert sums[r["team"]]==[r["w"],r["l"]]
        save(ROOT/"evidence/standings_dates.json",checkpoints);save(ROOT/"evidence/series.json",postrows)
        save(ROOT/"evidence/trades.json",trade_rows)
        write_rows(ROOT/"catalog/discoveries.csv",sorted(catalog,key=lambda r:(r["priority"],r["id"])))
if __name__=="__main__":run()

