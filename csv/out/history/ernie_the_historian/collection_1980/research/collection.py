"""Build the reader's season, franchise, board, game and briefing collections."""
from common import *
CLUB_TEXT=js(Path(__file__).with_name("club_editorial.json"))
SEASON_TEXT=js(Path(__file__).with_name("season_editorial.json"))
QUESTIONS=js(Path(__file__).with_name("questions.json"))
def winner(g):return g["away"] if g["ar"]>g["hr"] else g["home"]
def slot(v):
    if int(v["top_four_models"])==4:return "All four models"
    if int(v["top_four_models"])>=3:return "Defensible across three models"
    return "Closely contested"
def case(r):
    if r["role"] in ("SP","RP"):
        reg=f"{ip(r['outs'])} innings, {r['strikeouts']} strikeouts, "+(f"{r['saves']} saves" if r["role"]=="RP" else f"{r['wins']} wins")
        post=f"{ip(r['post_outs'])} postseason innings" if int(r["post_outs"]) else ""
    else:
        reg=f"{r['hits']} hits, {r['hr']} homers and {r['sb']} steals"
        post=f"{r['post_h']} hits in {r['post_pa']} postseason plate appearances" if int(r["post_pa"]) else ""
    tenure="one regular season" if r["regular_seasons"]=="1" else r["regular_seasons"]+" regular seasons"
    return f"{reg} in {tenure}"+(f", plus {post}" if post else "")+f". Primary-job franchise WAR was {float(r['raw_value']):.2f}."
def linkgame(y,id):return f"../games/{y}.md#game-{id}"
def run():
    db=connect();names=dict(db.execute("select pid,name from person"));teams={t:cityname(n) for t,n in db.execute("select team,name from team where year=1980")};ab=dict(db.execute("select team,abbr from team where year=1980"))
    B=load_boards("foundation");E=load_boards("extension");F=load_boards("frozen");stress=load_boards("stress")
    facts=js(ROOT/"evidence/club_facts.json");series=js(ROOT/"evidence/series.json");dates=js(ROOT/"evidence/standings_dates.json")
    allts=list(map(dict,db.execute("select * from team order by year,team")))
    data={y:js(ROOT/f"evidence/games/{y}.json") for y in range(1972,1981)}
    moments=defaultdict(list)
    for y,book in data.items():
        for g in book["games"]:
            for t,p,j,v in g["batting"]+g["pitching"]:
                if j=="B" and (v[2]>=2 or v[5]>=1 or v[1]>=3):
                    merit=v[2]+v[6]/3
                    line=f"{v[1]} hits in {v[0]} at-bats and {v[2]} RBI"
                elif j in ("S","R") and v[2]<=1 and (v[0]>=18 or (j=="R" and v[0]>=3 and v[8]==0 and (v[6] or v[7]>=2))):
                    merit=v[0]/4+v[5]/4-v[2]+v[7]/3
                    line=f"{ip(v[0])} innings, {v[1]} hits allowed and {v[5]} strikeouts"
                else:continue
                feature=next((x for x in ("Grand Series clincher","Conference series clincher","Division series clincher","complete no-hitter","cycle","largest winning deficit","longest regular game") if x in g["reasons"]),None)
                if feature is None:continue
                priority={"Grand Series clincher":9,"complete no-hitter":8,"cycle":7,"Conference series clincher":6,"Division series clincher":5}.get(feature,3)
                moments[t,p].append((priority,merit,y,g["gid"],line,g["day"],feature))
    groups0=groups(db);decisions=[];cardlines=[];extensions=[]
    def series_text(s):
        return f"{ab[s['winner']]} over {ab[s['loser']]}, {s['w']}–{s['l']}"
    for y,collection in data.items():
        title,a,b=SEASON_TEXT[str(y)]
        ts=[r for r in allts if r["year"]==y];sy=[s for s in series if s["year"]==y]
        final=sy[-1]
        lines=[f"# {title}","",f"*{y} ABL Chronicle · Ernie Bewell*","",a,"",b,"","## The six division races","",
            "The August 31 column gives the leader by games above .500 after completed games on that date or the last preceding game date. The final column records the official result. WC marks a postseason qualifier that finished outside first place.","",
            "| Division | Leader at end of August | Final regular-season records in official order |","|---|---|---|"]
        date=max(d for d in dates if d<=f"{y}-08-31" and d.startswith(str(y)))
        for key,ids in groups0.items():
            vals={t:dates[date][str(t)] for t in ids}
            lead=max(w-l for w,l in vals.values())
            standings=sorted([r for r in ts if r["team"] in ids],key=lambda r:(r["place"],r["team"]))
            lines.append(f"| {key.upper().replace('-',' ')} | "+", ".join(f"{ab[t]} {w}–{l}" for t,(w,l) in vals.items() if w-l==lead)+" | "+", ".join(f"{ab[r['team']]} {r['w']}–{r['l']}"+(" WC" if r["playoffs"] and r["place"]!=1 else "") for r in standings)+" |")
        lines+=["","## The path through October",""]
        for stage in ("Division series","Conference series","Grand Series"):
            lines.append("**"+stage+"** · "+" · ".join(f"[{series_text(s)}]({linkgame(y,s['gid'])})" for s in sy if s["round"]==stage));lines.append("")
        lines+=["## Who shaped the season","","| Conference | Danny Rodriguez MVP | Roger Clemens pitcher | Robin Yount rookie | John Franco reliever |","|---|---|---|---|---|"]
        for conf in (0,1):
            awards={a:(p,t) for a,p,t in db.execute("select code,pid,team from award where year=? and conf=? and finish=1 and code in (4,5,6,13)",(y,conf))}
            lines.append("| "+("NBC","ABC")[conf]+" | "+" | ".join(names[awards[c][0]]+" ("+ab[awards[c][1]]+")" for c in (5,4,6,13))+" |")
        leaders=[]
        for fam,field,unit in (("batting","h","hits"),("batting","hr","homers"),("pitching","k","strikeouts"),("pitching","s","saves")):
            result=list(db.execute(f"select pid,sum({field}) v from {fam} where year=? and kind='regular' group by pid order by v desc,pid",(y,)))
            value=result[0][1]
            leaders.append(", ".join(names[p] for p,v in result if v==value)+f" ({value} {unit})")
        lines+=["","Across the whole league, the regular-season leaders included "+"; ".join(leaders)+". The totals combine a player’s stints when he moved during the season."]
        if y>1972:
            prev={r["team"]:r["w"] for r in allts if r["year"]==y-1}
            delta=sorted([(r["w"]-prev[r["team"]],r["team"],r["w"]) for r in ts])
            down,up=delta[0],delta[-1]
            lines+=["",f"{teams[up[1]]} went from {prev[up[1]]} wins to {up[2]}, a gain of {up[0]}. At the other end, {teams[down[1]]} went from {prev[down[1]]} to {down[2]}. Those were the extremes in year-to-year wins."]
        for label,(n,ids) in collection["leaders"].items():
            g=next(g for g in collection["games"] if g["gid"]==ids[0])
            lines+=["",f"The season’s {'longest regular-season game lasted '+str(n)+' innings' if label.startswith('longest') else 'largest winning comeback erased '+str(n)+' runs'}. {teams[g['away']]} and {teams[g['home']]} played "+("one such game" if len(ids)>1 else "that game")+f" on {g['day']}. [Open its line score and log evidence]({linkgame(y,g['gid'])})."]
        if y==1972:lines+=["","[The original full-length inaugural retrospective](../../pilot_v1/articles/1972.md)"]
        lines+=["",f"[Historical games from {y}](../games/{y}.md) · [Source evidence](../evidence/games/{y}.json) · [Master index](../README.md)"]
        md(f"seasons/{y}.md",lines)
        gl=[f"# {y} · Games worth reopening","","*Native boxes and game logs · Ernie Bewell’s research desk*","",
            "Each entry identifies the half-inning when the eventual winner took its last lead. The score shown is at the end of that half-inning. The largest deficit compares the score after every half-inning. Asterisks in line scores mean the home side did not bat.",""]
        for g in sorted(collection["games"],key=lambda q:(q["day"],q["gid"])):
            gid=g["gid"];w=winner(g);inn,side,ar,hr=g["permanent"]
            best=max((r for r in g["batting"] if r[0]==w),key=lambda r:(r[3][2],r[3][6],r[3][1],-r[1]))
            starter=next(r for r in g["pitching"] if r[0]==w and r[2]=="S")
            gl += [f'<a id="game-{gid}"></a>',"",f"## {g['day']} · {ab[g['away']]} {g['ar']}, {ab[g['home']]} {g['hr']}","",
                 " · ".join(s.capitalize() for s in g["reasons"])+".",
                 "",f"{teams[w]} took the lead for good in the {'top' if side==0 else 'bottom'} of inning {inn}, which ended {ab[g['away']]} {ar}, {ab[g['home']]} {hr}. {names[best[1]]} had {best[3][1]} hits and {best[3][2]} RBI. Winning-side starter {names[starter[1]]} recorded {ip(starter[3][0])} innings, allowed {starter[3][1]} hits and struck out {starter[3][5]}.","",
                 " / ".join(ab[t]+" "+" ".join(str(x) if x is not None else "*" for x in row) for t,row in zip((g["away"],g["home"]),g["lines"]))+".","",
                 f"Native game {gid}. Box member `{g['source']}`. [Log excerpts and player lines](../evidence/games/{y}.json) · [Annual archive](../../../../../../data_raw/ootp_html/almanac_{y}.zip)",""]
        md(f"games/{y}.md",gl)
    for t,rs in sorted(B.items()):
        state=facts[str(t)];title,opening,judgment=CLUB_TEXT[str(t)]
        selected=rs[:3]+[rs[4] if t==3 else rs[3]]
        chosen={r["pid"] for r in selected}
        excluded=[r for r in rs if r["pid"] not in chosen][:2]
        sub=next(k for k,ids in groups0.items() if t in ids);st=[r for r in allts if r["team"]==t and r["year"]<=1980];current=next(r for r in allts if r["team"]==t and r["year"]==1981)
        octs=[s for s in series if t in (s["winner"],s["loser"])]
        w=sum(r["w"] for r in st);l=sum(r["l"] for r in st);clinches=sum(r["title"] for r in st)
        postw=sum(s["w"] if s["winner"]==t else s["l"] for s in octs);postl=sum(s["l"] if s["winner"]==t else s["w"] for s in octs)
        top=max(r["w"] for r in st);low=min(r["w"] for r in st)
        lines=[f"# {title}","",f"*{teams[t]} · Franchise history, 1972–1980 · Ernie Bewell*","",opening,"",
               f"The inaugural club went {st[0]['w']}–{st[0]['l']}. Over nine seasons {teams[t]} finished {w}–{l}, scoring {sum(r['rs'] for r in st):,} runs and allowing {sum(r['ra'] for r in st):,}. The high was {top} wins in "+", ".join(str(r["year"]) for r in st if r["w"]==top)+f". The low was {low} in "+", ".join(str(r["year"]) for r in st if r["w"]==low)+".",
               "","## The seasons","","| Year | W–L | Runs for / against | Division finish | October |","|---|---|---:|---:|---|"]
        for r in st:
            y=r["year"];os=[s for s in octs if s["year"]==y];where=("Won Grand Series" if r["title"] else "Lost "+os[-1]["round"].lower()+" to "+ab[os[-1]["winner"]] if os else "Did not qualify")
            lines.append(f"| [{y}](../seasons/{y}.md) | {r['w']}–{r['l']} | {r['rs']} / {r['ra']} | {r['place']} | {where} |")
        lines+=["","## A turning point and the people around it",""]
        if octs:
            rivals=Counter(s["winner"] if s["loser"]==t else s["loser"] for s in octs);opp,n=rivals.most_common(1)[0]
            s=next((s for s in octs if s["round"]=="Grand Series" and s["winner"]==t),octs[-1])
            lines+=[f"The club went {postw}–{postl} in postseason games and won {clinches} Grand Series. {teams[opp]} met it in {n} postseason "+("series" if n!=1 else "matchup")+f". One game to revisit is the {s['year']} {s['round'].lower()} clincher, when {teams[s['winner']]} finished a {s['w']}–{s['l']} series. [Reopen the game]({linkgame(s['year'],s['gid'])})."]
        else:lines+=["Four straight losses in New York at the end of 1972 decided the East. For nine years Philadelphia supplied no October appearances to compare. [The division race](../../pilot_v1/articles/1972.md)"]
        tr=state["trade"]
        if tr:
            v,row,p,day,other=tr;lines+=["",f"On {day}, {teams[t]} acquired {names[p]} in a trade with {teams[other]}. Across later completed seasons with the receiving club, excluding the trade year, {names[p]} supplied {v:.2f} primary-job WAR. The native transaction identifies the move. Subsequent stints establish what the club received on the field. [Trade ledger, raw row {row}](../evidence/trades.json)"]
        recs=state["records"];bat=next(x for x in recs if x["family"]=="batting" and x["stat"]=="war");pit=next(x for x in recs if x["family"]=="pitching" and x["stat"]=="war")
        lines+=["","## Exceptional seasons and other careers","",f"{names[bat['holders'][0][1]]} in {bat['holders'][0][0]} produced {bat['value']:.2f} batting WAR, the club’s best season by that measure. The pitching high was {names[pit['holders'][0][1]]} in {pit['holders'][0][0]} at {pit['value']:.2f} pitching WAR."]
        unusual=next(r for r in rs if int(r["pid"])==next((p for p in state["leads"].get("one club season",[]) if str(p) not in chosen),state["leads"]["one club season"][0]))
        lines+=["",f"**One season worth finding.** {unusual['name']} appears in the regular-season franchise ledger only in {unusual['years']}. {case(unusual)} A single club season can also be one stop in a longer ABL career. [Player directory](../catalog/players.csv)"]
        early=next((r for p in state["leads"].get("early departure",[]) for r in rs if int(r["pid"])==p and r["pid"]!=unusual["pid"]),None)
        if early:lines+=["",f"**An earlier career.** {early['name']} had already made the last ABL appearance found in the foundation before 1980. For this club: {case(early)}"]
        lines+=["","## Four franchise selections","",judgment,""]
        for r in selected:
            status="Closely contested editorial decision" if t==23 and int(r["pid"])==7 or t==3 and int(r["pid"])==25 else slot(r)
            if t==22 and int(r["pid"])==736:status="Creator-approved editorial selection"
            evidence=moments[t,int(r["pid"])]
            if evidence:
                _,_,my,mg,mline,mday,mfeat=max(evidence)
                reading=f" On {mday}, the box credits him with {mline}. [Open the game]({linkgame(my,mg)})."
            else:
                values=[(float(s[5:]),int(s[:4])) for s in r["yearly_war"].split(",") if s]
                best,by=max(values)
                clubseason=next(c for c in st if c["year"]==by)
                reading=f" His highest-value club season was {by}, when he contributed {best:.2f} WAR to a {clubseason['w']}–{clubseason['l']} team."
            lines+=[f"**{r['name']} · {r['role']}.** {case(r)}{reading} {status}.",""]
            decisions.append(dict(team=t,franchise=teams[t],pid=r["pid"],name=r["name"],role=r["role"],status=status,balanced_rank=r["balanced_rank"],balanced=r["balanced"],model_votes=r["top_four_models"],departure=int(r["balanced_rank"])>4))
        lines+=["**Strongest exclusions.** "+" ".join(f"{r['name']} ({r['role']}) — {case(r)}" for r in excluded),"",
                f"[Full Mount Rushmore evaluation](../rushmore/{ab[t].lower()}.md) · [The 1981 briefing card](../cards/{ab[t].lower()}.md)"]
        if t in (12,22,23):
            fn={12:"chicago",22:"philadelphia",23:"houston"}[t]
            lines+=["",f"[Approved pilot debate](../../edition_v2/articles/{fn}.md)"+(" · [Correction to the 1976 round](../METHODOLOGY.md#1976-houston-round)" if t==23 else "")]
        unresolved=QUESTIONS[t-1]
        lines+=["","## The open question","",unresolved+" The August 1981 card follows completed play without assigning a final result to that season.","","[League collection](../README.md) · [Club records and sources](../evidence/club_facts.json)"]
        md(f"franchises/{ab[t].lower()}.md",lines)
        card=state["current"][0];gap=card["mark"]-card["value"];stat={"h":"hits","hr":"home runs","sb":"steals","s":"saves","k":"strikeouts"}[card["stat"]]
        holder=", ".join(names[p]+f" ({y})" for y,p in card["holders"])
        mark=f"{names[card['pid']]} had {card['value']} {stat} through August 30. The completed-season franchise high was {card['mark']} by {holder}."
        ex=E[t][:4];fr=F[t][:4]
        current_names=lambda a:", ".join(r["name"] for r in a)
        ec= {r["pid"] for r in ex};fc={r["pid"] for r in fr}
        extensions.append(dict(team=t,franchise=teams[t],foundational_editorial=current_names(selected),refreshed=current_names(ex),frozen=current_names(fr),changed_refreshed=ec!=chosen,changed_frozen=fc!=chosen,anchors_disagree=ec!=fc))
        cardlines=[f"# {teams[t]} · August 30, 1981","",f"**For the booth.** {current['w']}–{current['l']} after {current['g']} games. {mark}","",
             "**Players connecting the two dates.**"]
        for r in selected:
            clubs=[teams[a] for a, in db.execute("select distinct team from participation where year=1981 and pid=? order by team",(int(r["pid"]),))]
            cardlines+=["",f"- {r['name']} — "+(", ".join(clubs)+" in the 1981 ABL game record." if clubs else "no 1981 ABL participation found by the cutoff.")]
        cardlines+=["",f"**Foundation selection through 1980.** {current_names(selected)}.","",f"**Updated balanced four.** {current_names(ex)}.","",f"**Balanced four with frozen 1980 references.** {current_names(fr)}.","",
            "The dated lists are comparative model results. Franchise recommendations use the completed nine seasons."]
        if t==23:cardlines+=["","Andrew Williamson’s 27 saves for St. Louis in 1981 belong to the Stallions. Scott Szell’s 27 starts and 14 wins by the cutoff belong to Houston."]
        cardlines+=["",f"[Franchise history](../franchises/{ab[t].lower()}.md) · [1981 board](../boards/{sub}/extension.csv) · [Frozen board](../boards/{sub}/frozen.csv)"]
        md(f"cards/{ab[t].lower()}.md",cardlines)
        rl=[f"# {teams[t]} · Mount Rushmore","","*Through the end of 1980 · Ernie Bewell*","",current_names(selected)+".","",judgment,"",
             "## The leading candidates","","Category columns show cumulative value, peak, longevity, historical impact and distinctions, on a 0–100 scale. Ranks are balanced / statistical greatness / franchise legacy / peak dominance. Complete ranks, inputs and missing-evidence bounds appear in the linked CSV.","",
             "| Player | Role | Value | Peak | Service | Impact | Distinctions | Score | Four ranks |","|---|---|---:|---:|---:|---:|---:|---:|---|"]
        for r in rs[:12]:
            cats=[f"{float(r[c]):.1f}" if r[c] else "unknown" for c in ("cumulative","peak_greatness","longevity","impact","distinctions")]
            rl.append("| "+" | ".join([r["name"],r["role"],*cats,f"{float(r['balanced']):.3f}"," / ".join(r[m+"_rank"] for m in MODELS)])+" |")
        rl+=["","## Selection evidence","",f"The fourth and fifth balanced scores are separated by {float(rs[3]['balanced'])-float(rs[4]['balanced']):.3f} points. Rankings use the unrounded values.",""]
        for r in selected+excluded:
            conf=next((d["status"] for d in decisions if d["team"]==t and d["pid"]==r["pid"]),"Strongest exclusion")
            cnt=sum(int(s["rank"])<=4 for s in stress[t] if s["pid"]==r["pid"])
            rl += [f"**{r['name']} — {conf}.** {case(r)} Top four in {r['top_four_models']} of four weighting models and {cnt} of twelve single-assumption tests.",""]
        cut=float(rs[3]["balanced"]);unknown=[r for r in rs if not r["peak_greatness"]];possible=[r["name"] for r in unknown if float(r["balanced_hi"])>=cut]
        rl += [f"Of {len(rs)} candidates, {len(unknown)} lack a measured peak. "+("The upper bounds can reach the fourth-place cut for "+", ".join(possible)+"; treat the boundary as provisional." if possible else "No missing-peak upper bound reaches the balanced fourth-place score."),"",
             f"[All {len(rs)} candidates and the other clubs in this division](../boards/{sub}/foundation.csv) · [All sensitivity tests](../boards/{sub}/stress.csv) · [Franchise history](../franchises/{ab[t].lower()}.md)"]
        md(f"rushmore/{ab[t].lower()}.md",rl)
    write_rows(ROOT/"catalog/selections.csv",decisions);write_rows(ROOT/"catalog/1981_comparison.csv",extensions)
if __name__=="__main__":run()

