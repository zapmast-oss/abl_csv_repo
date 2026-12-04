"""Generate the ABL ElevenLabs release and operator handoff."""
import argparse
import shutil
from reference_common import *
from game_index import collect,TARGETS
from players_records import *

OLD_REPLACE={"00-abl-historical-scope-and-method.md","91-1981-08-30-player-snapshot.md"}
CATEGORIES={"h":"hits","hr":"home runs","rbi":"runs batted in","d":"doubles","sb":"stolen bases",
            "w":"wins","s":"saves","k":"pitching strikeouts","outs":"innings pitched"}
STATIC_HEADER="ABL league 200. Foundational record through November 1, 1980. Major-league regular season and postseason use separate statistics."
DATED_HEADER=f"ABL league 200. Completed games through {CUTOFF}. The 1981 season is incomplete. Roster status comes from the associated August 31, 1981 capture."
LIMIT=240_000

class Documents:
    def __init__(self,base):
        self.base=base;self.files={}
    def text(self,name,title,scope,body,action="add",replaces=()):
        if isinstance(body,list):body="\n\n".join(body)
        data=(f"# {title}\n\n{scope}\n\n{body.strip()}\n").encode("utf8")
        assert 500<=len(data)<20_000_000,name
        p=self.base/name;p.write_bytes(data)
        self.files[name]={"action":action,"replaces":list(replaces),"bytes":len(data),"sha256":sha(p)}
    def shards(self,prefix,title,header,blocks,action="add",replaces=()):
        batch=[];size=len((header+title).encode("utf8"))+100;start=size;idx=1
        def write_parts():
            self.text(f"{prefix}-{idx:02d}.md",title+f" · Part {idx}",header,batch,action,replaces)
        for b in blocks:
            n=len(b.encode("utf8"))+2
            if batch and size+n>LIMIT:
                write_parts();idx+=1;batch=[];size=start
            batch.append(b);size+=n
        if batch:write_parts()
    def carry(self,p):
        output=self.base/p.name
        shutil.copyfile(p,output);self.files[p.name]={"action":"keep","replaces":[],"bytes":p.stat().st_size,"sha256":sha(output)}

def record_book(docs,people,clubs,game,tables,career,scope,folder):
    dated=scope=="1981"
    head=DATED_HEADER if dated else STATIC_HEADER
    prefix="92-1981-08-30" if dated else "60"
    rankings=ranking_rows(tables,career,scope)
    blocks=defaultdict(list);machine=[]
    for fam,kind,level,label,pairs in rankings:
        lines=[];k=0;tie=None
        for i,(value,r) in enumerate(pairs,1):
            if value!=tie:
                k=i;tie=value
            if level=="Career" and k>10 or level!="Career" and k>1:break
            pid=r["pid"]
            shown=display(value,"IP" if label=="Innings pitched" else label)
            yy=f", {r['year']}"+(" partial season" if r["year"]==1981 else "") if "year" in r else ""
            lines.append(f"- Rank {k}. {playerlabel(pid,people)}{yy}, {shown} {label}.")
            machine.append([scope,kind,fam,level,label,k,pid,r.get("year",""),shown,str(value)])
        label_kind="regular season" if kind=="regular" else "postseason"
        blocks[fam,kind].append(f"## {level} {label} · ABL {label_kind} {fam}\n\n"+"\n".join(lines))
    rules=("Career leaderboards show the top ten ranks and ties. Single-season records include every holder tied at rank one. "
           "Traded players’ qualifying same-season stints are combined. Rate ties compare exact ratios. WAR values are from the warehouse. "
           "Regular career rate minima are 1,000 PA or 500 innings pitched. Regular season minima are 503 PA or 162 IP through 1980 "
           "and 407 PA or 131 IP for partial 1981. Postseason career minima are 50 PA or 30 IP, and postseason season minima are 25 PA or 10 IP. "
           "Win percentage also requires 50 decisions for a regular career, ten for a regular season, or three in the postseason. "
           "An IP ending in .1 or .2 means one or two outs after the last full inning.")
    for (fam,kind),parts in sorted(blocks.items()):
        if dated and kind=="post":continue
        docs.text(f"{prefix}-{kind}-{fam}-records.md",f"ABL {kind if kind=='postseason' else 'postseason' if kind=='post' else 'regular season'} {fam} record book through {scope}",
                  head,[rules,*parts])
    games=defaultdict(list)
    for (end,kind,metric),(value,holders) in game["best"]:
        if end!=scope or dated and kind=="post":continue
        shown=innings(value) if metric=="Pitching outs" else value
        contest="regular season" if kind=="regular" else "postseason"
        lines=[]
        for y,g,t,p,d in holders:
            name=playerlabel(p,people) if p else clubs[t] if metric=="Team runs in a game" else "Game"
            lines.append(f"- {name}. {d}, native game {g}, {clubs[t]}.")
        title="Innings pitched by one pitcher" if metric=="Pitching outs" else metric
        games[kind].append(f"## {title} · {contest} single-game record\n\nRecord {shown}.\n"+"\n".join(lines))
    for kind,parts in games.items():
        caveat="Game Score uses the classic formula. Full games include extra innings. Ballpark, opposition and era adjustments are absent."
        docs.text(f"{prefix}-{kind}-single-game-records.md",f"ABL {'regular-season' if kind=='regular' else 'postseason'} single-game records through {scope}",
                  head,[caveat,*parts])
    return machine

def milestone_register(docs,people,clubs,game,career,statuses,folder):
    lookup={tuple(k):ls for k,ls in game["events"]}
    all_rows=[]
    blocks=defaultdict(list)
    approach=[]
    for scope,cut,header in (("1980",FOUNDATION,STATIC_HEADER),("1981",CUTOFF,DATED_HEADER)):
        for fam,group in (("batting","B"),("pitching","P")):
            for kind in ("regular","post"):
                if scope=="1981" and kind=="post":continue
                selected=defaultdict(list)
                for (k,p),line in career[fam][scope].items():
                    if k!=kind:continue
                    for stat in TARGETS:
                        if stat not in line:continue
                        # Strikeouts refer to pitchers, and a batter's doubles are distinct from pitching data.
                        if stat=="k" and fam!="pitching" or stat=="r" or stat=="h" and fam!="batting":continue
                        total=line[stat]
                        events=[e for e in lookup.get((kind,group,stat,p),[]) if e[0]<=cut]
                        assert stat in game["exceptions"] or sum(v[-1] for v in events)==total,(scope,kind,p,stat,total)
                        for milestone in TARGETS[stat]:
                            if total>=milestone:
                                options=[];days=defaultdict(list);prior=0
                                for e in events:days[e[0]].append(e)
                                for day,games in sorted(days.items()):
                                    incr=sum(e[-1] for e in games)
                                    if prior<milestone<=prior+incr:
                                        for i,e in enumerate(games):
                                            before={prior}
                                            for j,other in enumerate(games):
                                                if i!=j:before|={v+other[-1] for v in before if v+other[-1]<milestone}
                                            if any(v+e[-1]>=milestone for v in before):
                                                options.append(e)
                                        break
                                    prior+=incr
                                first=options[0][0] if options else ""
                                gids=" / ".join(str(e[2]) for e in options)
                                when=f"Reached {first} in native game {gids}, {clubs[options[0][3]]}." if len(options)==1 else (
                                    f"Reached {first}. Same-day possible native game IDs {gids}." if options else "Crossing date unverified.")
                                total_show=innings(total) if stat=="outs" else str(total)
                                target=milestone//3 if stat=="outs" else milestone
                                selected[stat,milestone].append((first,p,when,total_show))
                                all_rows.append([scope,kind,stat,target,p,first,gids,total_show])
                            elif scope=="1981" and kind=="regular" and total>0 and milestone-total<=(30 if stat=="outs" else 5 if stat in ("w","s") else 10):
                                current=statuses.get(p,{}).get("status")
                                played=game["last"].get(str(p),["",0])[1]==1981
                                if current!="Retired at capture" and (played or current=="Active ABL roster at capture"):
                                    approach.append((stat,milestone-total,p,milestone,total))
                for stat,goals in TARGETS.items():
                    for target in goals:
                        key=stat,target
                        if stat not in (BATTING if fam=="batting" else PITCHING) or (stat=="k" and fam=="batting"):continue
                        label=CATEGORIES[stat];shown=target//3 if stat=="outs" else target
                        if scope=="1981":
                            items=[x for x in selected[key] if not x[0] or x[0]>FOUNDATION]
                            if selected[key] and not items:continue
                        else:items=selected[key]
                        heading=f"## {shown:,} career {label} · {'Postseason' if kind=='post' else 'Regular season'}"
                        if items:
                            content="\n".join(f"- {playerlabel(p,people)}. {when} Total at cutoff {tot}." for first,p,when,tot in sorted(items))
                        elif not selected[key]:
                            content="No player reached this threshold by this cutoff."
                        else:continue
                        blocks[scope,kind].append(heading+"\n\n"+content)
    for (scope,kind),parts in sorted(blocks.items()):
        dated=scope=="1981"
        docs.shards("93-1981-08-30-milestones" if dated else f"61-{kind}-milestones",
            "ABL "+("new career milestones through August 30, 1981" if dated else f"{'postseason' if kind=='post' else 'regular-season'} career milestone register through 1980"),
            (DATED_HEADER+" Entries identify crossings since the 1980 foundation and thresholds still unachieved. See the foundation for earlier achievers." if dated else STATIC_HEADER),parts)
    watch=[]
    for stat,need,p,target,total in sorted(approach,key=lambda a:(a[0],a[1],a[2],a[3])):
        watch.append(f"- {playerlabel(p,people)} needs {innings(need) if stat=='outs' else need} more {CATEGORIES[stat]} "
                     f"to reach {target//3 if stat=='outs' else target:,}; as-of total {innings(total) if stat=='outs' else f'{total:,}' }.")
    docs.text("94-1981-08-30-milestones-watch.md","ABL regular-season career milestones approaching on August 30, 1981",DATED_HEADER,
              ["The watch lists players within 10 of a defined counting-stat benchmark, five wins or saves, or ten innings. "
               "The list includes players who appeared in 1981 or are documented on the active ABL roster, excluding captured retirees. "
               "Each total comes from the completed-game cutoff. The distance to a threshold supplies no forecast.",
               "## Approaching thresholds\n\n"+"\n".join(watch)])
    csvout(folder/"milestones.csv",("cutoff","competition","metric","threshold","player_id","date","native_game_ids","cutoff_total"),all_rows)
    return all_rows

def player_books(docs,db,people,clubs,game,career,field):
    directory=list(raw(COL/"catalog/players.csv"))
    foundation={int(r["pid"]):r for r in directory}
    selections=defaultdict(list)
    for r in raw(COL/"catalog/selections.csv"):
        selections[int(r["pid"])].append(r["franchise"])
    awards=award_index(db)
    statuses=status(db,foundation,game["last"])
    old_docs=tuple(f"40-player-directory-{i:02d}.md" for i in range(1,7))
    permanent=[];extension=[]
    sorted_people=sorted(foundation.items(),key=lambda kv:(kv[1]["name"].casefold(),kv[0]))
    extra_stats=supplemental(db)
    def extra_text(scope,fam,kind,p,pos=0):
        counts=extra_stats[scope,fam,kind,p,pos]
        values=[f"{label} {display(counts[k],label)}" for k,label in EXTRA[fam].items() if counts[k]]
        return " Supplemental nonzero native counts. "+" · ".join(values)+"." if values else ""
    for p in foundation:
        assert p in statuses
    def awards_by_year(pid,year):
        by=defaultdict(list)
        for y,t,a in awards[pid]:
            if (y==1981)==(year==1981):
                club=clubs.get(t)
                by[y].append(a+(f" ({club})" if club else ""))
        return " | ".join(f"{y} "+", ".join(sorted(set(v))) for y,v in sorted(by.items()))
    stats_1981=defaultdict(dict)
    for family in ("batting","pitching"):
        cols=BATTING if family=="batting" else PITCHING
        fields=",".join(f"sum({k}) {k}" for k in cols)
        for r in db.execute(f"select pid,kind,{fields} from {family} where year=1981 group by pid,kind"):
            stats_1981[r["pid"]][family]=dict(r)
    for p,r in sorted_people:
        sections=[f"## {playerlabel(p,people)} · Career through 1980",
                  f"Foundation appearances {r['first']}–{r['last']}. Clubs {r['club_names'].replace(' | ', ', ')}. "
                  f"Season affiliations {r['seasons'].replace('; ', ', ')}."]
        for kind in ("regular","post"):
            competition="Regular-season" if kind=="regular" else "Postseason"
            for fam in ("batting","pitching"):
                s=career[fam]["1980"].get((kind,p))
                if s and s["g"]:
                    sections.append(f"{competition} career {fam}. {statline(s,fam)}."+extra_text("1980",fam,kind,p))
        for f in field["1980",p]:
            if f["g"]:
                sections.append(f"Regular-season fielding at {POSITIONS.get(f['position'],str(f['position']))}. "
                                +" · ".join(f"{label} {display(f[k],label)}" for k,label in FIELD.items())+"."
                                +extra_text("1980","fielding","regular",p,f["position"]))
        a=awards_by_year(p,1980)
        if a:sections.append("Confirmed major honors. "+a+".")
        if selections[p]:sections.append("Accepted franchise Mount Rushmore. "+", ".join(selections[p])+".")
        permanent.append("\n\n".join(sections))
        q=statuses[p];parts=[f"## {playerlabel(p,people)} · August 1981 status and career update"]
        msg=f"{q['status']}."
        if q["team"]:msg+=f" Capture affiliation {q['team']} (league {q['league_id']}, team ID {q['team_id']})."
        if q["flags"]:msg+=" Roster records show "+", ".join(q["flags"])+"."
        joined=r["regular_or_post_clubs_1981"].replace(" | ",", ")
        parts.append(msg+(" 1981 ABL appearances with "+joined+"." if joined else " No ABL appearance in 1981 by August 30."))
        if q["last"]:
            day,year,gid,t,k=q["last"]
            alternatives=game.get("alternate_last",{}).get(str(p))
            if alternatives:
                detail=", ".join(f"{g[2]} ({clubs[g[3]]})" for g in alternatives)
                parts.append(f"Last observed ABL appearance date by cutoff {day}. Same-day native games {detail}. Exact order unverified.")
            else:
                parts.append(f"Last observed ABL appearance by cutoff {day}, {clubs[t]}, {'regular season' if k=='regular' else 'postseason'}, native game {gid} ({year}).")
        if q["reports"]:
            for day,mid,subject,remark,effective in q["reports"]:
                confirmed=f" Report explicitly dates retirement to {effective}." if effective else " Effective retirement date unverified from this report."
                label="Retirement announcement" if remark=="future timing in body" else "Retirement report"
                parts.append(f"{label} {day}, native message {mid}. {subject}.{confirmed}")
        elif q["status"]=="Retired at capture":
            parts.append("Effective retirement date unknown.")
        for fam,season in stats_1981[p].items():
            if season["g"]:
                totals=career[fam]["1981"]["regular",p]
                parts.append(f"1981 regular-season {fam} through August 30. {statline(season,fam)}."+extra_text("1981",fam,"regular",p))
                parts.append(f"Career regular-season {fam} through August 30, 1981. {statline(totals,fam)}.")
        for f in field["1981",p]:
            if f["g"]:
                parts.append(f"1981 fielding at {POSITIONS.get(f['position'],str(f['position']))}. "
                             +" · ".join(f"{label} {display(f[k],label)}" for k,label in FIELD.items())+"."
                             +extra_text("1981","fielding","regular",p,f["position"]))
        a=awards_by_year(p,1981)
        if a:parts.append("1981 major honors in the dated source. "+a+".")
        extension.append("\n\n".join(parts))
    gloss="Counting totals and rates use verified career stints. IP uses baseball notation. Batting and pitching WAR are distinct. Fielding innings and games are by position. Only nonzero supplemental counts are shown. Native labels are retained where the export does not establish a definition. Pitching leverage index is a rate and has no validated career aggregation here."
    docs.shards("70-player-encyclopedia","ABL foundational player encyclopedia with career statistics",STATIC_HEADER+" "+gloss,permanent,"replace",old_docs)
    docs.shards("95-1981-08-30-player-update","ABL player status and career updates",DATED_HEADER+
        " A status, announcement and last appearance are separate facts. Foundational player records carry the unchanged career lines and historical awards.",extension,"replace",("91-1981-08-30-player-snapshot.md",))
    return statuses,foundation,awards


def score(g,clubs):
    return f"{clubs[g['away']]} {g['ar']}, {clubs[g['home']]} {g['hr']}"

def almanac(docs,game,clubs,out):
    openers=[];new_openers=[];csv_games=[]
    lines_by_year=defaultdict(list)
    by_date=defaultdict(list)
    for g in game["games"]:
        by_date[g["year"],g["day"]].append(g)
    for (y,day),games in sorted(by_date.items()):
        reg=[g for g in games if g["kind"]=="regular"]
        blob=[f"## {day} · ABL game results"]
        for g in games:
            status="Regular season" if g["kind"]=="regular" else f"Postseason {g['round']} Game {g['series_game']}"
            blob.append(f"- {score(g,clubs)}. {status}. {g['innings']} innings. Native game {g['gid']}.")
            csv_games.append((y,day,g["gid"],g["kind"],g["round"],g["series_game"],g["away"],clubs[g["away"]],g["ar"],g["home"],clubs[g["home"]],g["hr"],g["innings"],g["source"],g["log"]))
        lines_by_year[y].append("\n".join(blob))
    for y in range(1972,1982):
        games=[g for g in game["games"] if g["year"]==y and g["kind"]=="regular"]
        day=games[0]["day"]
        first={}
        for g in games:
            for t in (g["away"],g["home"]):first.setdefault(t,g)
        assert set(first)==set(clubs)
        first_day=[g for g in games if g["day"]==day]
        msg=f"## Opening Day {y} · {day} · {len(first_day)} league games"
        for g in first_day:
            msg+=f"\n- {score(g,clubs)}. Native game {g['gid']}."
        msg+="\n\n"+f"### {y} first regular-season game for each franchise"
        for t,g in sorted(first.items(),key=lambda item:clubs[item[0]]):
            result="won" if (g["ar"]>g["hr"])==(g["away"]==t) else "lost"
            msg+=f"\n- {clubs[t]} {result} on {g['day']}. {score(g,clubs)}. Native game {g['gid']}."
        (new_openers if y==1981 else openers).append(msg)
        pfx=f"96-1981-08-30-almanac" if y==1981 else f"80-almanac-{y}"
        docs.shards(pfx,f"{y} ABL chronological game results and native IDs",DATED_HEADER if y==1981 else STATIC_HEADER,lines_by_year[y])
    docs.text("62-opening-day-1972-1980.md","ABL Opening Day results and every franchise opener, 1972–1980",STATIC_HEADER,openers)
    docs.text("97-1981-opening-day.md","ABL Opening Day 1981 results and franchise openers",DATED_HEADER,new_openers)
    columns=("year","date","native_game_id","competition","series_round","series_game","away_id","away","away_runs","home_id","home","home_runs","innings","box_source","log_source")
    csvout(out/"games.csv",columns,csv_games)
    return openers,new_openers

def acceptance(folder,people,clubs,tables,career,milestones,statuses,foundation,game,records):
    home_runs=[r for r in milestones if r[:4]==["1981","regular","hr",300]]
    assert len(home_runs)==1 and home_runs[0][4:]==[2955,"1981-04-24","203","337"],home_runs
    winner=home_runs[0]
    target_game=next(g for g in game["games"] if g["year"]==1981 and g["gid"]==203)
    game_names=score(target_game,clubs)
    all_cycles=[r for r in tables["batting"] if r["kind"]=="regular" and r["hr"]==55 and r["year"]<=1980]
    assert {(people[r["pid"]],r["year"]) for r in all_cycles}=={("Adan Reid",1973),("Jeremy Campbell",1976),("Jeremy Campbell",1977)}
    early=next(g["day"] for g in game["games"] if g["year"]==1972 and g["kind"]=="regular")
    assert early=="1972-04-03"
    open_games=[g for g in game["games"] if g["year"]==1972 and g["kind"]=="regular" and g["day"]==early]
    assert len(open_games)==10
    active=[(people[p],p,statuses[p]["team"]) for p,r in foundation.items() if r["first"]=="1972" and statuses[p]["status"]=="Active ABL roster at capture"]
    active.sort()
    assert all(name and team for name,p,team in active)
    # Rank retired examples by total native batting WAR and pitching WAR within their own disciplines.
    retired=[p for p,s in statuses.items() if s["status"]=="Retired at capture"]
    assert len(retired)==823 and sum(s["status"]=="Active ABL roster at capture" for s in statuses.values())==589
    highlights=[]
    for fam in ("batting","pitching"):
        ranked=sorted(((career[fam]["1980"]["regular",p]["war"],p) for p in retired if ("regular",p) in career[fam]["1980"]),reverse=True)[:5]
        highlights.extend(f"- {playerlabel(p,people)} · {fam} WAR {display(w,'WAR')}. Last observed ABL game {statuses[p]['last'][0] if statuses[p]['last'] else 'unknown'}." for w,p in ranked)
    key=["# Ernie Bewell historical reference · Verified answer key","",
         "Answers use the 1972–1980 foundation and the separately dated August 30, 1981 extension. Roster answers use the accompanying August 31 capture. The complete list of inaugural-season active players appears below.","",
         "## Who has reached 300 regular-season career home runs?",
         "Through 1980, nobody. Through August 30, 1981, Jeremy Campbell alone had reached the mark, with 337 career home runs.","",
         "## When did Jeremy Campbell hit his 300th home run?",
         f"April 24, 1981, playing for {clubs[18]}, in native game 203. {game_names}. The validated 1981 batting line takes him from 299 to 300.","",
         "## Who had 2,000 career hits or 200 career wins?",
         "Nobody through either cutoff. Josh Haderer led in hits with 1,665 through 1980 and 1,713 at the August 1981 cutoff. Pablo Magana led with 139 wins through 1980. Jose Contreras led with 147 wins through August 30, 1981.","",
         "## Who hit 55 home runs in a single season?",
         *[f"- {people[r['pid']]} in {r['year']}." for r in sorted(all_cycles,key=lambda r:r["year"])],"",
         "## What happened on Opening Day 1972?",
         "April 3, 1972. Ten games opened the inaugural regular season.",
         *[f"- {score(g,clubs)} · native game {g['gid']}." for g in open_games],"",
         "## Which inaugural-season players remain active?",
         f"{len(active)} players who appeared in 1972 were on an active ABL roster at the capture. This counts explicit active-roster flags.",
         *[f"- {name} (ID {p}), {club}." for name,p,club in active],"",
         "## Which prominent players had retired?",
         "These examples are the top five captured retirees by foundational batting WAR and the top five by foundational pitching WAR. Last appearance is independently dated.",
         *highlights,"",
         "## Who holds the major career and single-season batting and pitching records?",
         "The listed season and career record holders include ties under the published qualification rules.","",
         "| Cutoff | Competition | Record | Holder | Value |","|---|---|---|---|---|"]
    major={"Hits","Home runs","Runs batted in","Stolen bases","AVG","OPS","Wins","Saves","Strikeouts","ERA","Innings pitched"}
    for scope,kind,fam,level,label,rank,p,y,shown,_ in records:
        if rank==1 and label in major and kind=="regular":
            key.append(f"| {'Through 1980' if scope=='1980' else 'Through Aug. 30, 1981'} | Regular season | {level} {label} | {people[p]}"+(f", {y}" if y else "")+f" | {shown} |")
    key.extend(["","## Who won the 1980 Grand Series, and how can I check a game?",
          "Detroit won in seven games over Houston. The date and native game ID identify each game. The postseason chronology lists the round and game number. The local game lookup opens the matching archived box and log.","",
          "## What does a retirement report establish?",
          "An announcement supplies the announcement date. A stated and corroborated effective date may also be reported. A last observed appearance and a retirement flag by themselves supply no effective date.","",
          "## What was the longest foundational regular-season game?",
          "Cincinnati beat Denver 3–1 in 22 innings on August 17, 1977, native game 1449. Postseason has its own game records. The result and native log reference are in the chronological Almanac.","",
          "## What did Ernesto Marroquin do before his regular-season ABL debut?",
          "He got seven scoreless outs for Houston in Game Three of the October 27, 1980 Grand Series. His regular-season ABL debut was April 8, 1981. The eligibility rule that applied to him remains unresolved.","",
          "For factual checks use the cutoff, competition and native evidence named in the relevant record or Almanac document. This file is for testing the agent after indexing."])
    (folder/"ACCEPTANCE_TESTS.md").write_text("\n".join(key)+"\n",encoding="utf8")
    return len(active)

def handoff(out,docs,sig,validation):
    items=docs.files
    counts=Counter(x["action"] for x in items.values())
    total=sum(i["bytes"] for i in items.values());delta=sum(i["bytes"] for i in items.values() if i["action"]!="keep")
    manifest=dict(cutoff=CUTOFF,foundation=FOUNDATION,counts=dict(counts),documents=len(items),bytes=total,delta_bytes=delta,input_signature=sig,
                  validated=validation,files=items)
    save(out/"verification.json",manifest)
    groups=[
        "# Upload and replacement instructions",
        f"Upload directory: {docs.base}",
        f"Complete library: {len(items)} Markdown files, {total:,} bytes. The delta is {counts['add']+counts['replace']} files, {delta:,} bytes. "
        f"Largest file is {max(i['bytes'] for i in items.values()):,} bytes.",
        "For an agent with the original package attached, leave every Keep file attached. Upload the Add and Replace files and attach them in Auto mode with RAG. "
        "Wait for indexing to finish, then detach the previous files named in the replacement column. The replacement groups are many-to-many. "
        "Existing file IDs can remain attached for all Keep entries. For a fresh agent, attach the full upload directory.",
        "The original 317 notable game accounts are preserved in the nine unchanged season documents. The result-only Almanac supplies full scores and native IDs. "
        "The local lookup provides archived box scores and logs in addition to the Markdown retriever.",
        "Allow for the full file size plus existing indexed workspace documents, and temporary overlap while replacing earlier files. "
        "ElevenLabs measures RAG capacity against original file size. The expanded collection is above the 2 MB Starter limit and within the published 20 MB Creator limit on its own. "
        "[ElevenLabs RAG limits](https://elevenlabs.io/docs/eleven-agents/customization/knowledge-base/rag)",
        "The operator instructions, verification records, scripts, acceptance key and machine-readable evidence sit outside the upload folder.",
        "## Exact document list\n\n| Action | Upload filename | Bytes | Previous documents to detach |\n|---|---|---:|---|",
    ]
    table=[]
    for n,info in sorted(items.items()):
        table.append(f"| {info['action'].title()} | [{n}](upload/{n}) | {info['bytes']:,} | "+", ".join(info["replaces"])+" |")
    (out/"UPLOAD_LIST.md").write_text("\n\n".join(groups)+"\n"+"\n".join(table)+"\n",encoding="utf8")

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=ROOT)
    args=parser.parse_args();out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=True)
    if out!=ROOT and (out.exists() and any(out.iterdir())):
        raise SystemExit("Replay directory must be empty.")
    upload=out/"upload";upload.mkdir(exist_ok=True)
    evidence=out/"evidence";evidence.mkdir(exist_ok=True)
    prior_output=js(out/"verification.json")["files"] if (out/"verification.json").exists() else {}
    sig=check_inputs()
    db=connect()
    people={r["pid"]:r["name"] for r in db.execute("select * from person")}
    clubs={int(r["team"]):r["franchise"] for r in raw(COL/"catalog/selections.csv")}
    game=collect(db,evidence,sig)
    counts=Counter((g["year"]==1981,g["kind"]) for g in game["games"])
    assert dict(counts)=={(False,"regular"):17497,(False,"post"):370,(True,"regular"):1571}
    assert len({(g["year"],g["gid"]) for g in game["games"]})==19438
    assert sum(g["scoreboard"]==0 for g in game["games"])==11
    tables,career,field=data(db)
    docs=Documents(upload)
    for p in sorted((OLD/"upload").glob("*.md")):
        if p.name in OLD_REPLACE or p.name.startswith("40-player-directory-"):continue
        docs.carry(p)
    previous=OLD/"upload/00-abl-historical-scope-and-method.md"
    base=read(previous).split("\n\n",1)[1]
    docs.text(previous.name,"ABL historical scope, sources and Mount Rushmore method",STATIC_HEADER,
              [base,"## Using the reference collection\n\nCareer totals, league record books, milestones and opening-game results have dedicated references. "
               "The permanent foundation ends November 1, 1980. Dated updates use 1981 completed games through August 30. "
               "Active roster flags come from the associated August 31 capture. Exact effective retirement dates require date-specific evidence. "
               "The game-year and native ID together identify every game. The chronological Almanac records results. The separate notable game accounts preserve historical narrative."],
              "replace",(previous.name,))
    records=[]
    for scope in ("1980","1981"):records.extend(record_book(docs,people,clubs,game,tables,career,scope,evidence))
    csvout(evidence/"leaderboards.csv",("cutoff","competition","discipline","period","metric","rank","player_id","season","value","exact_value"),records)
    statuses,foundation,awards=player_books(docs,db,people,clubs,game,career,field)
    first_year=sorted((people[p],p,q["team"]) for p,q in statuses.items()
                      if q["status"]=="Active ABL roster at capture" and foundation[p]["first"]=="1972")
    docs.text("98-1981-08-30-inaugural-players-active.md","1972 ABL inaugural-season players on active rosters at the August 1981 capture",DATED_HEADER,
              [f"The active-roster export identifies {len(first_year)} foundational players who appeared in 1972 and were on active ABL rosters at capture.",
               "## Documented active players\n\n"+"\n".join(f"- {name} (ID {p}), {club}." for name,p,club in first_year)])
    milestones=milestone_register(docs,people,clubs,game,career,statuses,evidence)
    almanac(docs,game,clubs,evidence)
    active=acceptance(out,people,clubs,tables,career,milestones,statuses,foundation,game,records)
    save(evidence/"player_status.json",statuses)
    for name,old in prior_output.items():
        if name not in docs.files:
            stale=upload/name
            assert stale.parent==upload and stale.suffix==".md" and sha(stale)==old["sha256"],stale
            stale.unlink()
    assert set(p.name for p in upload.iterdir())==set(docs.files),"Stale document in upload directory"
    assert len(foundation)==2231 and len(clubs)==24
    validation={"foundational_regular_games":17497,"foundational_postseason_games":370,"extension_games":1571,
         "unique_game_keys":19438,"preserved_notable_games":317,"foundation_players":2231,"franchise_openers":240,
         "active_1972_at_capture":active,"milestone_rows":len(milestones),"season_and_career_record_rows":len(records),
         "retired_status":dict(Counter(s["status"] for s in statuses.values())),
         "verified_effective_date_reports":sum(bool(r[-1]) for s in statuses.values() for r in s["reports"]),
         "game_reconciliation_exceptions":game["exceptions"]}
    handoff(out,docs,sig,validation)
    print("Reference files",len(docs.files),"bytes",sum(i["bytes"] for i in docs.files.values()),flush=True)
if __name__=="__main__":main()


