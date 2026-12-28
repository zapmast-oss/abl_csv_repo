"""Write the local library, franchise and player cross-references, and searchable offline catalog."""
from common import *
from html import escape
from reader import render_all
FEATURES={"two-hundred":"The night Philadelphia got to 200 and lost nine runs","neuman":"One at-bat for the championship","sass":"Give Frank Sass one run",
          "reis":"The center fielder who waited until the twenty-second","rick":"One center fielder, five sets of colors","arena":"Five years of Brent Arena",
          "two-no-hitters":"No hits, no walks, and somebody still reached","two-clinchers":"Cory Lynn turns up twice"}
def run():
    db=connect();teams={t:cityname(n) for t,n in db.execute("select team,name from team where year=1980")};ab=dict(db.execute("select team,abbr from team where year=1980"))
    selections=read(ROOT/"catalog/selections.csv");players=read(ROOT/"catalog/players.csv");discoveries=read(ROOT/"catalog/discoveries.csv");pname={p:n for p,n in db.execute("select pid,name from person")}
    seasons=js(Path(__file__).with_name("season_editorial.json"));book={y:js(ROOT/f"evidence/games/{y}.json") for y in range(1972,1981)}
    games={(y,g["gid"]):g for y,v in book.items() for g in v["games"]};entries=[]
    ss={r["pid"]:[] for r in selections}
    for r in selections:ss[r["pid"]].append(r["franchise"])
    index=["# The first nine seasons of the Action Baseball League","","*Ernie Bewell, National Beat Writer · Foundational collection, 1972–1980*","",
           "[Read **The Baseball We Never Saw**](INTRODUCTION.md) · [Executive historical briefing](BRIEFING.md) · [Search players, games and discoveries](browse.html)","",
           "## Start with a story","", "[Seven Outs Before Opening Day — the inaugural discovery](../pilot_v1/articles/marroquin.md)",""]
    for slug,title in FEATURES.items():index.extend([f"- [{title}](features/{slug}.md)"])
    index+=["","## Enter by season","","| Season | Chronicle | Games and series clinchers |","|---|---|---|"]
    for y in book:index.append(f"| {y} | [{seasons[str(y)][0]}](seasons/{y}.md) | [Game index](games/{y}.md) |")
    index+=["","## Enter by conference and division","","[National Baseball Conference](#nbc) · [American Baseball Conference](#abc)"]
    for key,ids in groups(db).items():
        c,d=key.split("-")
        if d=="east":index+=["",f'<a id="{c}"></a>',"",f"### {('National' if c=='nbc' else 'American')} Baseball Conference",""]
        index+=["",f"**{d.title()}** · [Full foundation board](boards/{key}/foundation.csv) · [Sensitivity results](boards/{key}/stress.csv)","",
                "| Franchise history | Mount Rushmore | Through August 30, 1981 |","|---|---|---|"]
        for t in ids:
            slug=ab[t].lower();index.append(f"| [{teams[t]}](franchises/{slug}.md) | [Four selections and strongest exclusions](rushmore/{slug}.md) | [Briefing card](cards/{slug}.md) |")
    index+=["","## Enter by player, game or discovery","","[Search the collection offline](browse.html) · [Player directory, including retired players](catalog/players.csv) · [96 selection slots](catalog/selections.csv) · [Discovery catalog](catalog/discoveries.csv) · [Dated 1981 comparisons](catalog/1981_comparison.csv)","",
        "## Evidence and editorial boundaries","","[Frozen methodology and discrepancy report](METHODOLOGY.md) · [Independent verification](evidence/validation.json) · [Clean replay and resources](evidence/reproduction.json) · [Release manifest](manifest.json) · [Division checkpoints](progress.json)"]
    md("README.md",index)
    for r in players:
        ids=[int(x) for x in r["club_ids"].split("|")];p=r["pid"]
        detail=r["seasons"]+". "+("Retired flag at capture. " if r["retired_at_capture"]=="1" else "")+"Through August 30, 1981: "+(r["regular_or_post_clubs_1981"] or "no ABL appearance found")+"."
        entries.append(["Player",r["name"],r["first"]+"–"+r["last"],ids,detail+(" Selected by "+", ".join(ss[p])+"." if p in ss else ""),f"Player {p}",[[teams[t],"franchises/"+ab[t].lower()+".md"] for t in ids],p])
    for (y,gid),g in games.items():
        entries.append(["Game",f"{teams[g['away']]} {g['ar']}, {teams[g['home']]} {g['hr']}",g["day"],[g["away"],g["home"]],", ".join(g["reasons"])+f". {g['innings']} innings.",g["source"],[["Open game",f"games/{y}.md#game-{gid}"]],str(gid)])
    for r in discoveries:
        ids=[int(v) for v in r["clubs"].split("|") if v];ps=[int(v) for v in r["players"].split("|") if v]
        gid=int(r["game"] or 0);period=r["period"];y=int(period[:4]);links=[]
        if (y,gid) in games:links.append(["Game",f"games/{y}.md#game-{gid}"])
        elif gid:links.append(["Native annual archive",f"../../../../../data_raw/ootp_html/almanac_{y}.zip"])
        if r["id"].startswith("feature-"):links.append(["Feature",r["evidence"]])
        if r["id"]=="inaugural-7142":links.append(["Seven Outs Before Opening Day","../pilot_v1/articles/marroquin.md"])
        for t in ids:links.append([ab[t],"franchises/"+ab[t].lower()+".md"])
        entries.append(["Discovery",r["fact"],period,ids,r["significance"]+" "+r["remaining_question"]+" Use: "+r["application"]+".",r["evidence"],links,r["kind"]+" "+r["id"]+" "+" ".join(str(p)+" "+pname[p] for p in ps)])
    template=Path(__file__).with_name("browse_template.html").read_text(encoding="utf8")
    def enc(obj):return json.dumps(obj,ensure_ascii=False,separators=(",",":")).replace("<","\\u003c")
    write(ROOT/"browse.html",template.replace("/*CATALOG*/[]",enc(entries)).replace("/*TEAMS*/{}",enc(teams)).replace("/*LIBRARY*/{}",enc(render_all())))
if __name__=="__main__":run()

