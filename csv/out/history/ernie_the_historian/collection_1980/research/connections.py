"""Link exact games across cutoffs, verify notable stories and add league/franchise milestones."""
from common import *
from events import audit,text_of
from verify_events import get_detail
def run():
    db=connect();names=dict(db.execute("select pid,name from person"));teams={t:cityname(n) for t,n in db.execute("select team,name from team where year=1980")}
    ab=dict(db.execute("select team,abbr from team where year=1980"));rosters=defaultdict(lambda:defaultdict(set))
    boards=load_boards("foundation");ranks={(t,int(r["pid"])):r for t,rs in boards.items() for r in rs}
    clubscores=defaultdict(float)
    for (t,p),r in ranks.items():clubscores[p]=max(clubscores[p],float(r["raw_value"]))
    games={r["gid"]:dict(r) for r in db.execute("select * from game where year=1981 and kind='regular'")}
    for family,split in (("players_game_batting","0"),("players_game_pitching_stats","1")):
        for r in audit.raw(family):
            gid=int(r["game_id"])
            if gid in games and r["year"]=="1981" and r["league_id"]=="200" and r["split_id"]==split:
                rosters[gid][int(r["team_id"])].add(int(r["player_id"]))
    past={};nod=[];folds={}
    for y in range(1972,1981):
        book=js(ROOT/f"evidence/games/{y}.json")
        for g in book["games"]:
            if "complete no-hitter" in g["reasons"]:
                t,p,j,v=next(r for r in g["pitching"] if r[2]=="S" and r[3][1]==0 and r[3][-1] and r[3][0]>=27)
                nd=dict(year=y,gid=g["gid"],day=g["day"],team=t,pid=p,walks=v[4],strikeouts=v[5])
                if not v[4]:
                    with ZipFile(ARCHIVES/f"almanac_{y}.zip") as z:
                        b=z.read(g["source"]);log=z.read(g["log"]);chunks=b.split(b"<b>Batters Faced: </b>")
                        nd["batters_faced"]=get_detail(b"<b>Batters Faced: </b>"+chunks[2 if t==g["home"] else 1],b"Batters Faced")[p][0]
                        rows=[text_of(s) for s in re.findall(rb"<tr\b[^>]*>(.*?)</tr>",log,re.S)]
                        wanted="TOP" if t==g["home"] else "BOTTOM";half="";reached=[]
                        for line in rows:
                            if re.fullmatch(r"(TOP|BOTTOM) OF THE \d+\w*",line):half=line.split()[0]
                            if half==wanted and re.match("(Batting|Pinch Hitting):",line) and any(k in line.lower() for k in ("reached on error","hit by pitch","base on balls","interference")):reached.append(line)
                        assert reached and nd["batters_faced"]>27
                        nd["baserunner_plays"]=reached
                nod.append(nd)
            if g["kind"]=="post" or "largest winning deficit" in g["reasons"]:
                for t in (g["away"],g["home"]):
                    members=sorted({r[1] for r in g["batting"]+g["pitching"] if r[0]==t})
                    for ix,p in enumerate(members):
                        for q in members[ix+1:]:past[p,q]=(y,g["gid"],t)
    best={}
    for gid,g in sorted(games.items(),key=lambda x:(x[1]["day"],x[0])):
        for p in rosters[gid][g["away"]]:
            for q in rosters[gid][g["home"]]:
                key=tuple(sorted((p,q)))
                if key not in past:continue
                y,oldgid,t=past[key]
                for club,first,second in ((g["away"],p,q),(g["home"],q,p)):
                    score=(min(clubscores[p],clubscores[q]),clubscores[p]+clubscores[q],g["day"],-gid,-first,-second)
                    if club not in best or score>best[club][0]:
                        best[club]=(score,dict(game=gid,day=g["day"],club=club,pid=first,opponent_pid=second,opponent=(g["home"] if club==g["away"] else g["away"]),former_club=t,former_year=y,former_game=oldgid))
    assert len(best)==24
    oldclubs=defaultdict(lambda:defaultdict(set))
    for y,t,p in db.execute("select distinct year,team,pid from participation"):oldclubs[p][y].add(t)
    returns=defaultdict(list)
    for p,ys in oldclubs.items():
        for t in ys.get(1981,()):
            earlier=[y for y in ys if y<1980 and t in ys[y]]
            if earlier and t not in ys.get(1980,set()) and any(ys.get(y,set())-{t} for y in range(max(earlier)+1,1981)):returns[t].append(p)
    connection={}
    for t,(_,rec) in best.items():
        returning=sorted(returns[t],key=lambda p:(-clubscores[p],p))
        connection[t]={**rec,"returns":returning}
        p,q=rec["pid"],rec["opponent_pid"];y=rec["former_year"];gid=rec["former_game"]
        card=ROOT/f"cards/{ab[t].lower()}.md"
        original=card.read_text(encoding="utf8").split("\n## Across the diamond")[0].rstrip()
        extra=[original,"","## Across the diamond","",f"{names[p]} and {names[q]} appeared for {teams[rec['former_club']]} in the same {y} game. On {rec['day']} they appeared on opposite sides for {teams[t]} and {teams[rec['opponent']]}. This establishes a shared lineup and a later meeting between clubs. [Historical game]({f'../games/{y}.md#game-{gid}'}) · [1981 game and player keys](../evidence/connections.json)"]
        if returning:
            p=returning[0];prior=max(y for y in oldclubs[p] if y<1980 and t in oldclubs[p][y]);away=sorted({x for y in range(prior+1,1981) for x in oldclubs[p].get(y,()) if x!=t})
            extra+=["",f"**A return.** {names[p]} played here in {prior}, later appeared for "+", ".join(teams[x] for x in away)+", and had played for the club again by the cutoff."]
        write(card,"\n".join(extra)+"\n")
    save(ROOT/"evidence/connections.json",connection)
    awards=[dict(r) for r in db.execute("select * from award where code=7 and finish=1 and pid=2026 order by year")]
    assert [(r["year"],r["team"],r["pos"]) for r in awards]==[(y,t,8) for y,t in zip(range(1973,1981),(22,13,13,13,13,20,1,17))]
    b1975=next(g for g in js(ROOT/"evidence/games/1975.json")["games"] if g["gid"]==1916)
    assert b1975["deficit"]==9 and b1975["lines"][1][-2:]==[7,3]
    assert max(js(ROOT/f"evidence/games/{y}.json")["leaders"]["largest winning deficit"][0] for y in range(1972,1981) if y!=1975)<9
    assert len(nod)==13 and sum(x["walks"]==0 for x in nod)==2
    assert {(g["winner"],g["loser"],g["round"]) for g in js(ROOT/"evidence/games/1976.json")["series"] if 9385 in g["ids"]}=={(15,23,"Conference series")}
    save(ROOT/"evidence/feature_checks.json",dict(complete_no_hitters=nod,pete_rick_gloves=awards,
        player_stints=[dict(r) for r in db.execute("select pid,year,team,kind from participation where pid in (25,26,302,425,609,869,1433,1558,2026,7142) order by pid,year,team,kind")],
        arena_retired=db.execute("select retired_at_capture from person where pid=425").fetchone()[0],
        corrected_1976_game=9385,correct_round="ABC Championship Series",schuckman_200th_and_nine_run_comeback=[1975,1916],new_series_mvp_credit_for_corrected_game=0))
    cards=[r for r in read(ROOT/"catalog/discoveries.csv") if not r["id"].startswith(("mark-","arc-","identity-","feature-"))]
    def extend(id,kind,date,ts,ps,g,fact,why,source,question,application,priority):
        cards.append(dict(id=id,kind=kind,period=date,clubs="|".join(map(str,ts)),players="|".join(map(str,ps)),game=g,fact=fact,significance=why,evidence=source,remaining_question=question,application=application,priority=priority,status="verified"))
    for fam,stat,threshold in (("batting","h",1000),("batting","hr",200),("batting","sb",200),("pitching","w",100),("pitching","s",150),("pitching","k",1000)):
        counts=Counter()
        for y,t,p,v in db.execute(f"select year,team,pid,sum({stat}) from {fam} where year<=1980 and kind='regular' group by 1,2,3 order by year,team,pid"):
            before=counts[t,p];counts[t,p]+=v
            if before<threshold<=counts[t,p]:
                extend(f"mark-{t}-{p}-{stat}","career milestone",str(y),[t],[p],"",f"{names[p]} passed or reached {threshold} franchise {stat.upper()} for {teams[t]} during {y}, finishing the season on {counts[t,p]}.",
                       "A club career mark survives team changes.",f"players_career_{fam}_stats.csv; split 1, team {t}, player {p}","Which game contained the crossing?","Franchise record watch",2)
    for t in teams:
        ts=list(db.execute("select year,w,l,playoffs from team where team=? and year<=1980 order by year",(t,)));octs=[r[0] for r in ts if r[3]]
        extend(f"identity-{t}","franchise development","1972-1980",[t],[],"",f"{teams[t]} qualified in "+(", ".join(map(str,octs)) if octs else "none of the nine seasons")+".",
               "Locates the franchise's October opportunities in time.","team_history.csv and audited schedules","Which games in the closest race changed the outcome?","Team history briefing",2)
    for t,rs in boards.items():
        for r in rs[:12]:
            vals=[(int(s[:4]),float(s[5:])) for s in r["yearly_war"].split(",") if s]
            if len(vals)<3:continue
            hi=max(vals,key=lambda s:s[1]);last=vals[-1]
            if hi[0]>=last[0] or hi[1]-last[1]<4:continue
            p=int(r["pid"])
            extend(f"arc-{t}-{p}","career trajectory",f"{hi[0]}-{last[0]}",[t],[p],"",f"{r['name']} supplied {hi[1]:.2f} primary-job WAR in {hi[0]} and {last[1]:.2f} in the last foundational club season, {last[0]}.",
                   "Documents an observed change in seasonal contribution.",f"frozen board {t}/{p}, yearly_war","How much came from playing time, injury, a move or performance?","Career retrospective",3)
    for code,title,ts,ps,y,g in (("neuman","Neuman's championship pinch double",[2,21],[869],1975,9380),
       ("two-hundred","Schuckman's 200th hit in a nine-run comeback",[22,21],[153],1975,1916),("sass","Sass's 1-0 Game Seven",[4,23],[1433],1977,9381),
       ("reis","Reis's 22nd-inning homer",[14,13],[609],1977,1449),("rick","Eight straight center-field Gloves with five clubs",[22,13,20,1,17],[2026],1980,None),
       ("arena","Arena's five-season Denver career",[13],[425],1976,None),("two-clinchers","Cory Lynn in two title clinchers",[1],[302],1978,9390),
       ("two-no-hitters","Two walk-free no-hitters with baserunners",[9,10],[1558,26],1975,None)):
        extend("feature-"+code,"finished investigation",str(y),ts,ps,g or "",title+".","Fully reported feature with native evidence.","features/"+code+".md","See the dated limits in the profile.","Baseball Observer feature",1)
    write_rows(ROOT/"catalog/discoveries.csv",sorted(cards,key=lambda r:(int(r["priority"]),r["id"])))
if __name__=="__main__":run()

