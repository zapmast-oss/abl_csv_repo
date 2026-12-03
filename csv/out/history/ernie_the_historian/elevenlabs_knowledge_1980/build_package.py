"""Package the accepted Ernie collection as local Markdown. No statistics or uploads."""
import csv
import hashlib
import io
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
HISTORY = PACKAGE.parent
COL = HISTORY / "collection_1980"
PILOT = HISTORY / "pilot_v1"
ED = HISTORY / "edition_v2"
UPLOAD = PACKAGE / "upload"
BASE = ("Action Baseball League (ABL), league 200. Foundational history covers the 1972–1980 "
        "completed seasons, ending November 1, 1980. Honors are assigned to the seasons they recognize.")
DATED = ("Action Baseball League (ABL), league 200. Historical snapshot through August 30, 1981. "
         "The 1981 season was still in progress. Live league questions require separately dated current intelligence.")
DIVISIONS = {
    "nbc-east":"mia atl cha tb", "nbc-central":"dal det min chi", "nbc-west":"pho sd la sf",
    "abc-east":"ny bos pit phi", "abc-central":"cin nas stl hou", "abc-west":"den lv por sea",
}
ABBR = dict(enumerate("mia pho atl dal det cha sd tb la sf min chi den cin ny nas lv por stl bos pit phi hou sea".split(),1))
LINK = re.compile(r"\[([^\]\n]+)\]\(([^)\n]+)\)")
GAME_HEADER = re.compile(r'<a id="game-(\d+)"></a>\s*\n\s*## [^\n]+\n')
outputs = {}
inputs = {}

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def read(p):
    inputs[p.relative_to(HISTORY).as_posix()] = sha(p)
    return p.read_text(encoding="utf-8-sig")

def js(p):
    return json.loads(read(p))

def rows(p):
    return list(csv.DictReader(io.StringIO(read(p))))

def seal(folder):
    files=js(folder/"manifest.json")["files"]
    for r in files:
        p=folder/r["path"]
        assert sha(p)==r["sha256"],p
        if "bytes" in r:
            assert p.stat().st_size==r["bytes"],p
    return len(files)

def clean(text):
    """Remove local navigation and retain native game identifiers from inline links."""
    def label(m):
        game=re.search(r"/games/(\d{4})\.md#game-(\d+)$",m[2])
        return f"{m[1]} (native game {game[2]}, {game[1]})" if game else m[1]
    lines=[]
    for line in text.splitlines():
        if re.fullmatch(r'\s*<a id="[^"]+"></a>\s*',line):
            continue
        if line.lstrip().startswith("[") and LINK.search(line) and not LINK.sub("",line).strip(" .·"):
            continue
        lines.append(LINK.sub(label,line))
    return re.sub(r"\n{3,}","\n\n","\n".join(lines)).strip()

def article(text,depth=2):
    return re.sub(r"^(#{1,5}) ",lambda m:"#"*min(6,len(m[1])+depth-1)+" ",clean(text),flags=re.M)

def source(*paths):
    return "**Source evidence.** "+", ".join(p.relative_to(HISTORY).as_posix() for p in paths)+"."

def emit(name,title,scope,parts,**counts):
    content="\n\n".join((f"# {title}",scope,*parts)).strip()+"\n"
    assert not LINK.search(content) and "<a id=" not in content and "\ufffd" not in content,name
    data=content.encode("utf8")
    assert 500<=len(data)<20_000_000 and len(content)<300_000,(name,len(data))
    f=UPLOAD/name
    f.write_bytes(data)
    outputs[name]=dict(title=title,bytes=len(data),sha256=sha(f),counts=counts)

def build():
    checked={p.name:seal(p) for p in (COL,PILOT,ED)}
    assert "including Atlanta’s selection of Jose Martinez" in read(HISTORY/"ACCEPTANCE.md")
    manifest=js(COL/"manifest.json")
    audit=HISTORY/"audits/2026-11-30_v1"
    for p,key in ((PILOT/"manifest.json","pilot_manifest_sha256"),(ED/"manifest.json","protected_method_sha256"),
                  (audit/"manifest.json","audit_manifest_sha256"),(audit/"evidence/input_fingerprints.csv","source_register_sha256")):
        assert sha(p)==manifest[key],p
    validation=js(COL/"evidence/validation.json")
    players=rows(COL/"catalog/players.csv")
    selections=rows(COL/"catalog/selections.csv")
    discoveries=rows(COL/"catalog/discoveries.csv")
    bracket=js(COL/"evidence/series.json")
    comparison=rows(COL/"catalog/1981_comparison.csv")
    names={r["pid"]:r["name"] for r in players}
    clubs={r["team"]:r["franchise"] for r in selections}
    assert len(names)==len(players)==validation["unique_foundation_players"]==2231
    assert len({r["id"] for r in discoveries})==len(discoveries)==validation["discovery_entries"]==2029
    assert len(selections)==validation["slots"]==96
    assert len(clubs)==len(comparison)==24 and set(Counter(r["team"] for r in selections).values())=={4}
    assert len(bracket)==63
    assert [(r["team"],r["name"]) for r in selections if r["departure"]=="True"]==[("3","Jose Martinez")]
    UPLOAD.mkdir(exist_ok=True)
    method=read(COL/"METHODOLOGY.md")
    limits=method.split("## Limitations carried forward\n",1)[1].split("## Verification",1)[0]
    scoring=method.split("## What the scores mean\n",1)[1].split("## Research outside the score",1)[0]
    emit("00-abl-historical-scope-and-method.md","ABL historical scope, sources and Mount Rushmore method",BASE,[
        "## Historical boundaries\n\nThe collection reconciles 17,497 regular-season games, 370 postseason games and all 216 franchise-seasons. "
        "The separately dated August 30, 1981 extension covers 1,571 completed games. Current league intelligence requires its own as-of date. "
        "Use the season together with the native game ID to identify a game.",
        "## Mount Rushmore evaluation\n\n"+clean(scoring),
        "## Editorial decisions\n\nErnie Bewell’s historical recommendations evaluate each player’s work for the franchise in question. "
        "Atlanta’s accepted selection of Jose Martinez over Jose Contreras is the only league-wide editorial departure from the balanced top four. "
        "Houston’s Andrew Williamson selection over Scott Szell remains closely contested. Philadelphia’s fourth selection is Jorge Bailon.",
        "## Open historical questions and evidence limits\n\n"+clean(limits),
        source(HISTORY/"ACCEPTANCE.md",COL/"METHODOLOGY.md",ED/"METHODOLOGY.md",COL/"evidence/validation.json")])
    game_count=0
    winners=[]
    for y in range(1972,1981):
        chron=COL/f"seasons/{y}.md"
        game=COL/f"games/{y}.md"
        book=COL/f"evidence/games/{y}.json"
        by_id={g["gid"]:g for g in js(book)["games"]}
        series=[s for s in bracket if s["year"]==y]
        assert len(series)==7
        results=[]
        for s in series:
            assert s["gid"] in by_id and s["gid"]==s["ids"][-1]
            w,l=(clubs[str(t)] for t in (s["winner"],s["loser"]))
            results.append(f"- {y} {s['round']}. {w} defeated {l} {s['w']} games to {s['l']}. Clinched {s['end']} in native game {s['gid']}.")
            if s["round"]=="Grand Series":
                winners.append((y,w,l,s["w"],s["l"]))
        parsed=GAME_HEADER.split(read(game))
        assert len(parsed[1::2])==len(by_id) and {int(i) for i in parsed[1::2]}==set(by_id)
        rendered=[]
        for gid,body in zip(parsed[1::2],parsed[2::2]):
            g=by_id[int(gid)]
            a,h=(clubs[str(g[k])] for k in ("away","home"))
            kind="regular season" if g["kind"]=="regular" else "postseason"
            match=next((s for s in series if g["gid"] in s["ids"]),None)
            if match:
                kind="postseason, "+match["round"]+f" Game {match['ids'].index(g['gid'])+1}"
            assert f"Native game {gid}." in body
            rendered.append(f"### {g['day']} · {a} {g['ar']}, {h} {g['hr']}\n\nABL {kind}. Native game ID {gid}. "
                            f"{g['innings']} innings. Largest deficit the winner erased was {g['deficit']} runs.\n\n"+clean(body))
        game_count+=len(rendered)
        extras=[]
        if y==1972:
            p=PILOT/"articles/1972.md"
            extras=[article(read(p)),source(p)]
        emit(f"10-season-{y}.md",f"{y} ABL season, standings, postseason and notable games",BASE,[
            article(read(chron)),f"## {y} postseason series results\n\n"+"\n".join(results),*extras,
            f"## {y} verified game accounts\n\nAn asterisk in a line score marks a home half-inning that was not played.\n\n"
            +"\n\n".join(rendered),source(chron,game,COL/"evidence/series.json",book)],
            seasons=1,series=7,games=len(rendered))
    assert game_count==validation["native_games_in_feature_packets"]==317 and len(winners)==9

    dated=[]
    for division,slugs in DIVISIONS.items():
        sections=[]
        for slug in slugs.split():
            tid=str(next(t for t,s in ABBR.items() if s==slug))
            team=clubs[tid]
            chosen=[r for r in selections if r["team"]==tid]
            f=COL/f"franchises/{slug}.md"
            b=COL/f"rushmore/{slug}.md"
            c=COL/f"cards/{slug}.md"
            history,board,card=read(f),read(b),read(c)
            assert all(r["name"] in history and r["name"] in board for r in chosen)
            assert len(re.findall(r"^\| \[19\d\d\]",history,re.M))==9
            names_selected="\n".join(f"- {r['name']} (player ID {r['pid']}, {r['role']}). {r['status']}. "
                f"Balanced rank {r['balanced_rank']}. Top four under {r['model_votes']} of four weighting models." for r in chosen)
            sections.extend([f"## {team} · Franchise history through 1980\n\n"+article(history,3),
                f"### {team} · Accepted Mount Rushmore selections through 1980\n\n"+names_selected,article(board,3),source(f,b)])
            row=next(r for r in comparison if r["team"]==tid)
            for field in ("foundational_editorial","refreshed","frozen"):
                assert row[field] in card,(slug,field)
            dated.extend([f"## {team} · August 30, 1981 snapshot\n\n"+article(card,3),source(c)])
        emit(f"20-{division}-franchise-histories-and-mount-rushmore.md",division.upper().replace("-"," ")+
             " franchise histories and Mount Rushmore through 1980",BASE,sections,franchises=4,club_seasons=36,selections=16)

    stories=[COL/"INTRODUCTION.md",*sorted((COL/"features").glob("*.md")),PILOT/"articles/discoveries.md",
        PILOT/"articles/marroquin.md",PILOT/"articles/games.md",*[ED/f"articles/{club}.md" for club in ("philadelphia","houston","chicago")]]
    profiles=[]
    for p in stories:
        story=read(p)
        cut=re.split(r"^### Through (?:games of )?August 30, 1981\s*$",story,maxsplit=1,flags=re.M)
        if len(cut)>1:
            dated.extend([f"## August 30, 1981 snapshot · {p.stem.title()}\n\n"+clean(cut[1]),source(p)])
        story=cut[0]
        if p==ED/"articles/houston.md":
            old="Game Two of the **1976** Grand Series"
            assert story.count(old)==1 and "**The game was Game Two of the ABC Championship Series.**" in method
            story=story.replace(old,"Game Two of the **1976 ABC Championship Series** on October 17, 1976 (native game 9385)")
            profiles.append(article(story))
            profiles.append(source(p,COL/"METHODOLOGY.md"))
        else:
            profiles.extend([article(story),source(p)])
    emit("30-players-stories-and-landmark-games.md","ABL player profiles, landmark games and historical discoveries",
         BASE+" Any explicitly dated 1981 references describe the historical snapshot.",profiles,stories=len(stories))

    people=sorted(players,key=lambda r:(r["name"].casefold(),int(r["pid"])))
    for i,start in enumerate(range(0,len(players),400),1):
        subset=people[start:start+400]
        parts=[f"## {r['name']} · Player ID {r['pid']}\n\nFoundational ABL appearance span {r['first']}–{r['last']}. "
               f"Franchises: {r['club_names'].replace(' | ', ', ')}. Recorded seasons and club abbreviations: "
               +r["seasons"].replace("; ",", ")+"." for r in subset]
        emit(f"40-player-directory-{i:02}.md",f"ABL historical player directory · {subset[0]['name']} through {subset[-1]['name']}",
             BASE,[*parts,source(COL/"catalog/players.csv")],players=len(parts))

    groups=defaultdict(list)
    trades=js(COL/"evidence/trades.json")
    trade_names={}
    for trade in trades:
        for name,pid in re.findall(r"<([^<>]+):player#(\d+)>",trade["summary"]):
            trade_names.setdefault(pid,name)
    for r in discoveries:
        year=r["period"][:4]
        era="1972-1974" if year<="1974" else "1975-1977" if year<="1977" else "1978-1980"
        kind=r["kind"]
        if kind=="trade":
            key="trades-"+era
        elif kind in ("game performance","postseason series","largest winning deficit","longest regular game"):
            key="games-"+era
        elif kind in ("franchise development","finished investigation","career milestone","career trajectory","unusual career"):
            key="milestones-franchises-and-features"
        elif kind in ("October honor","fielding honors","relief specialist","no scored individual honor"):
            key="player-awards-and-specialists"
        else:
            key="player-careers-and-opportunities"
        subjects=[clubs[t] for t in r["clubs"].split("|") if t]
        for pid in filter(None,r["players"].split("|")):
            if pid in names:
                subjects.append(f"{names[pid]} (player ID {pid})")
            else:
                assert kind=="trade" and pid in trade_names,r["id"]
                subjects.append(f"{trade_names[pid]} (transaction player ID {pid})")
        text=f"## {r['period']} · {kind.title()} · {r['id']}\n\n{r['fact']} {r['significance']}"
        if subjects:
            text+=" **Subjects.** "+", ".join(subjects)+"."
        if r["game"]:
            text+=f" **Native game.** {r['game']} ({year})."
        text+=f" **Evidence.** {r['evidence'].rstrip('.')}. **Open question.** {r['remaining_question']} "
        text+=f"**Editorial use.** {r['application'].rstrip('.')}. **Status.** {r['status']}. **Priority.** {r['priority']}."
        groups[key].append(text)
    for key,parts in sorted(groups.items()):
        emit(f"50-discoveries-{key}.md","ABL discovery catalog · "+key.replace("-"," "),BASE,
             [*parts,source(COL/"catalog/discoveries.csv")],discoveries=len(parts))
    emit("90-1981-08-30-franchise-snapshot.md","ABL historical snapshot through August 30, 1981 · Franchise briefing cards",
         DATED,dated,franchise_cards=24)
    statuses=[]
    for r in people:
        joined=r["regular_or_post_clubs_1981"].replace(" | ",", ")
        seen=f"ABL appearances with {joined}." if joined else "No ABL appearance found by August 30, 1981."
        flag="Retired at capture" if r["retired_at_capture"]=="1" else "Retirement flag unset at capture"
        statuses.append(f"- {r['name']} (player ID {r['pid']}). {seen} {flag}.")
    emit("91-1981-08-30-player-snapshot.md","ABL historical snapshot through August 30, 1981 · Foundational players",DATED,
         ["The retirement flag describes this capture. An unset flag supplies no retirement date or active-roster confirmation.",
          "\n".join(statuses),source(COL/"catalog/players.csv")],player_snapshot_rows=len(statuses))
    assert {p.name for p in UPLOAD.iterdir()}==set(outputs)
    for path,h in inputs.items():
        assert sha(HISTORY/path)==h,path
    return dict(accepted_collection_manifest=sha(COL/"manifest.json"),protected_manifest_entries=checked,grand_series=winners,
         correction="1976 game 9385. Felix Alvarez’s walk-off was in ABC Championship Series Game Two.",
         source_files=inputs,upload_files=outputs)

def main():
    result=build()
    (PACKAGE/"verification.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    total=sum(r["bytes"] for r in outputs.values())
    lines=["# ElevenLabs upload list","",
           "Upload the Markdown documents in the upload folder and attach them to the Ernie Bewell agent.","",
           f"The package contains {len(outputs)} UTF-8 Markdown documents totaling {total:,} bytes. "
           "Files beginning with 90 and 91 contain the separately dated August 30, 1981 historical snapshot.","",
           "Use Auto document mode with RAG enabled. The complete package exceeds the published 2 MB Starter RAG allowance. "
           "A Creator or higher workspace needs enough of its plan’s total allowance available for this package and any existing indexed documents. "
           "[Upload documentation](https://elevenlabs.io/docs/eleven-agents/customization/knowledge-base/manage-documents) · "
           "[RAG documentation](https://elevenlabs.io/docs/eleven-agents/customization/knowledge-base/rag)","",
           "| Exact upload filename | Contents | Bytes |","|---|---|---:|"]
    for filename,r in sorted(outputs.items()):
        lines.append(f"| [{filename}](upload/{filename}) | {r['title']} | {r['bytes']:,} |")
    lines+=["","The build script and verification record are local handoff files. Detailed analytical boards, archive logs, the HTML reader and the SQLite warehouse stay in the accepted local collection. "
           "The upload contains the editorial evaluations, supporting ranks and historical facts drawn from those sources.",
           "", "[Source mapping and checksums](verification.json) · [Accepted collection](../collection_1980/README.md) · [Final acceptance](../ACCEPTANCE.md)",""]
    (PACKAGE/"UPLOAD_LIST.md").write_text("\n".join(lines),encoding="utf8")
    print(len(outputs),"Markdown documents,",total,"bytes")
if __name__=="__main__":
    main()

