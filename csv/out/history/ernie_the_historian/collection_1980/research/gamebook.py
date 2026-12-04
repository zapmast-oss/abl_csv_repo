"""Scan all foundation line scores. Return to boxes and full logs for the selected games."""
from common import *
from events import text_of
from verify_events import native
ROWS=re.compile(rb"<tr\b[^>]*>(.*?)</tr>",re.S|re.I)
INN=re.compile(rb'<td class="dc">(\d+|X|x)</td>')
def lines(blob,g):
    head=blob.split(b"<!--RECAP",1)[0]
    inn=[INN.findall(row) for row in ROWS.findall(head) if b'<td class="dc"><b>' in row]
    assert len(inn)==2 and len(inn[0])==len(inn[1]),(g["year"],g["gid"])
    values=[[int(x) if x.isdigit() else None for x in side] for side in inn]
    assert [sum(x or 0 for x in s) for s in values]==[g["ar"],g["hr"]]
    winner=0 if g["ar"]>g["hr"] else 1
    score=[0,0];states=[]
    for n in range(len(values[0])):
        for k in (0,1):
            runs=values[k][n]
            if runs is None:continue
            score[k]+=runs
            states.append((n+1,k,*score,score[winner]-score[1-winner]))
    last_nonlead=max((i for i,s in enumerate(states) if s[-1]<=0),default=-1)
    return dict(innings=len(inn[0]),deficit=max(0,-min(s[-1] for s in states)),permanent=states[last_nonlead+1][:4],lines=values)
def get_series(games):
    pairs=defaultdict(list)
    for g in games:
        if g["kind"]=="post":pairs[tuple(sorted((g["away"],g["home"])))].append(g)
    prior=Counter();result=[]
    for pair,group in sorted(pairs.items(),key=lambda q:(q[1][0]["day"],q[0])):
        a,b=pair; stage=prior[a]
        assert stage==prior[b]
        wins=Counter(g["away"] if g["ar"]>g["hr"] else g["home"] for g in group)
        champion=max(pair,key=lambda t:wins[t]);other=next(t for t in pair if t!=champion)
        assert wins[champion]==4 and group[-1]["away" if group[-1]["ar"]>group[-1]["hr"] else "home"]==champion
        prior[champion]+=1;prior[other]+=1
        result.append(dict(round=("Division series","Conference series","Grand Series")[stage],winner=champion,loser=other,w=wins[champion],l=wins[other],ids=[g["gid"] for g in group],end=group[-1]["day"]))
    assert len(result)==7
    return result
def packet(g,z,summary,reasons):
    blob=z.read(g["source"]);path=f"almanac_{g['year']}/game_logs/log_{g['gid']}.html"
    raw=z.read(path);rows=[text_of(s) for s in ROWS.findall(raw)]
    inning,side,a,h=summary["permanent"]
    heading=("TOP" if side==0 else "BOTTOM")+f" OF THE {inning}"
    start=next(i for i,s in enumerate(rows) if re.fullmatch(heading+r"(ST|ND|RD|TH)",s))
    end=next(i for i in range(start+1,len(rows)) if re.match(r"(Top|Bottom) of the \d+\w+ over",rows[i]))
    def plays(start,end):
        arr=[]
        for s in rows[start:end]:
            if re.match(r"(Batting|Pinch Hitting):",s):arr.append(s)
        return arr
    recap=re.search(rb'<!--RECAP_TEXT_START-->(.*?)<!--RECAP_TEXT_END-->',blob,re.S)
    bat=[];pit=[]
    for team,p,j,v in native(blob,[g["away"],g["home"]]):
        (bat if j=="B" else pit).append([team,p,j,v])
    return dict(**g,**summary,reasons=sorted(reasons),log=path,decisive_half=plays(start+1,end),inning_end=rows[end],
                batting=bat,pitching=pit,last_batter=next((s for s in reversed(rows) if re.match(r"(Batting|Pinch Hitting):",s)),""),
                recap_lead=text_of(recap[1]).split('"')[0].strip() if recap else "")
def run():
    out=ROOT/"evidence/games"
    with connect() as db:
        for y in range(1972,1981):
            dest=out/f"{y}.json"
            if dest.exists():continue
            gs=[dict(g) for g in db.execute("select * from game where year=? and kind in ('regular','post') order by day,gid",(y,))]
            games={g["gid"]:g for g in gs}
            series=get_series(gs)
            markers=defaultdict(set)
            for r in series:markers[r["ids"][-1]].add(r["round"]+" clincher")
            leaders=defaultdict(tuple);perclub=defaultdict(tuple)
            ev=js(ED/f"evidence/games_{y}.json")
            for gid,t,p,j,v,tags in ev["events"]:
                for tag in ("cycle","complete no-hitter"):
                    if tag in tags:markers[gid].add(tag)
            with ZipFile(ARCHIVES/f"almanac_{y}.zip") as z:
                sums={}
                for g in gs:
                    gid=g["gid"];s=lines(z.read(g["source"]),g);sums[gid]=s
                    if g["kind"]!="regular":continue
                    for label,v in (("longest regular game",s["innings"]),("largest winning deficit",s["deficit"])):
                        old=leaders.get(label,(0,[]))
                        if v>old[0]:leaders[label]=(v,[gid])
                        elif v==old[0]:old[1].append(gid)
                    w=g["away"] if g["ar"]>g["hr"] else g["home"]
                    best=(s["deficit"],s["innings"],-gid)
                    if best>perclub[w]:perclub[w]=best
                for k,(v,ids) in leaders.items():
                    for gid in ids:markers[gid].add(k)
                for t,(_,_,gid) in perclub.items():markers[-gid].add("club comeback of season")
                if y==1974:
                    mx=max(g["day"] for g in gs if g["kind"]=="regular")
                    for g in gs:
                        if g["kind"]=="regular" and g["day"]==mx:markers[g["gid"]].add("regular-season tiebreaker")
                picked=[packet(games[gid],z,sums[gid],markers[gid]) for gid in sorted(markers)]
                save(dest,dict(year=y,series=series,leaders=leaders,games=picked,official_games=len(gs),
                        source_zip_sha256=digest(ARCHIVES/f"almanac_{y}.zip")))
                print(y,len(picked),flush=True)
if __name__=="__main__":run()

