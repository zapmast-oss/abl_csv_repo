"""Seal the local collection after the clean replay, editorial checks and link audit."""
from common import *
import subprocess
from events import audit,text_of
from verify_events import native
from reader import render_all
from urllib.parse import unquote

def run():
    assert ROOT==EDITION
    frozen=protected();db=connect()
    results=js(ROOT/"evidence/validation.json");replayed=js(ROOT/"evidence/reproduction.json");browser=js(ROOT/"evidence/reader_check.json")
    assert results["status"]=="passed" and replayed["clean_replay"]=="passed" and browser["status"]=="passed"
    for path in replayed["verified_files"]:assert (ROOT/path).is_file()
    for k in ("franchises","rushmore","cards"):assert len(list((ROOT/k).glob("*.md")))==24
    for k in ("seasons","games"):assert len(list((ROOT/k).glob("*.md")))==9
    assert len(list((ROOT/"features").glob("*.md")))==8
    assert (ROOT/"INTRODUCTION.md").read_text(encoding="utf8").splitlines()[0]=="# The Baseball We Never Saw: Rediscovering the First Nine Seasons of the Action Baseball League"
    def games(y,g):
        with ZipFile(ARCHIVES/f"almanac_{y}.zip") as z:
            box=z.read(f"almanac_{y}/box_scores/game_box_{g}.html")
            logs=[text_of(s) for s in re.findall(rb"<tr\b[^>]*>(.*?)</tr>",z.read(f"almanac_{y}/game_logs/log_{g}.html"),re.S)]
        teams=db.execute("select away,home from game where year=? and gid=?",(y,g)).fetchone()
        return {tuple(r[:3]):r[3] for r in native(box,teams)},logs
    def total(sql,expected,params=()):
        got=db.execute(sql,params).fetchone()[0];assert got==expected,(got,expected)
    z,l=games(1975,1916);assert z[22,153,"B"][1]==2 and any("Gary Schuckman" in x and "SINGLE" in x for x in l)
    milestone=next(m for m in js(ED/"evidence/story_checks.json")["schuckman_milestones"] if m["game"]==1916)
    assert milestone["season_before"]==198 and milestone["season_after"]==200
    ron,l=games(1975,9380);assert ron[2,869,"B"][0:3]==[1,1,2] and ron[2,1440,"S"][:6]==[27,10,1,1,0,4]
    assert any("Pinch Hitting:" in x and "Ron Neuman" in x and "DOUBLE" in x and x.count("scores")==2 for x in l)
    sass,l=games(1977,9381);assert sass[4,1433,"S"][:6]==[27,3,0,0,3,2]
    assert any("Davon Rentz" in x and "tags up, SCORES" in x for x in l)
    reis,l=games(1977,1449);assert reis[14,609,"B"][:3]==[6,1,2] and any("Scott Reis" in x and "3-0: 2-RUN HOME RUN" in x for x in l)
    total("select count(*) from award where pid=609 and code=5 and finish=1 and year<=1980",5)
    total("select sum(hr) from batting where year<=1980 and team=13 and pid=425 and kind='regular'",161)
    total("select retired_at_capture from person where pid=425",1)
    for y,g,hr,rbi in ((1974,9396,1,2),(1978,9390,1,3)):
        v,l=games(y,g);assert (v[1,302,"B"][5],v[1,302,"B"][2])==(hr,rbi)
    atl,l=games(1972,9391);assert atl[3,25,"B"][3]>0 and atl[3,25,"B"][5]>0
    assert any("Grand Championship Series MVP" in r["entry"] and r["pid"]=="25" and r["year"]=="1972" and r["individual_check"]=="matched" for r in read(PILOT/"evidence/award_code_checks.csv"))
    hist=js(ROOT/"evidence/series.json");assert len(hist)==63 and len({s["year"] for s in hist if s["round"]=="Grand Series"})==9
    assert all(s["winner"]==23 for s in hist if 14 in (s["winner"],s["loser"]) and 23 in (s["winner"],s["loser"]))
    assert sum(14 in (s["winner"],s["loser"]) and 23 in (s["winner"],s["loser"]) for s in hist)==4
    total("select count(*) from game where year=1980 and kind='regular' and (away=2 and ar>hr or home=2 and hr>ar)",107)
    selected=read(ROOT/"catalog/selections.csv");cnt=Counter(r["pid"] for r in selected)
    assert list(cnt.values()).count(2)==6 and max(cnt.values())==2
    assert sum(r["model_votes"]=="4" for r in selected)==73
    eligible=read(ROOT/"catalog/players.csv");assert sum(r["retired_at_capture"]=="1" for r in eligible)==823
    ledger=read(ROOT/"catalog/discoveries.csv");assert len(ledger)==results["discovery_entries"] and any(r["id"]=="inaugural-7142" for r in ledger)
    mark=sum(1 for r in ledger if r["kind"]=="career milestone")
    for t_str,summary in js(ROOT/"evidence/club_facts.json").items():
        if not summary["trade"]:continue
        value,row,p,date,other=summary["trade"];t=int(t_str)
        trade=db.execute("select * from movement where source_row=?",(row,)).fetchone()
        assert trade["day"]==date and {trade["team0"],trade["team1"]}=={t,other} and f":player#{p}>" in trade["description"]
    for t,rec in js(ROOT/"evidence/connections.json").items():
        y=rec["former_year"];gid=rec["former_game"];team=rec["former_club"]
        facts,_=games(y,gid);in_game={p for t0,p,j in facts if t0==team}
        assert {rec["pid"],rec["opponent_pid"]}<=in_game
        game=db.execute("select day,away,home from game where year=1981 and gid=? and kind='regular'",(rec["game"],)).fetchone()
        assert game[0]==rec["day"] and {game[1],game[2]}=={int(t),rec["opponent"]}
    cc=read(ROOT/"catalog/1981_comparison.csv");assert [sum(r[c]=="True" for r in cc) for c in ("changed_refreshed","changed_frozen","anchors_disagree")]==[11,11,5]
    anchors={};links=0
    for f in ROOT.rglob("*.md"):
        content=f.read_text(encoding="utf8")
        for link in re.findall(r"\[[^\]]+\]\(([^)]+)\)",content):
            if link.startswith(("http:","https:")):raise ValueError(("external dependency",f,link))
            target,_,anchor=link.partition("#");path=(f.parent/unquote(target)).resolve() if target else f
            if path!=ROOT/"manifest.json":assert path.is_file(),(f,link)
            if anchor:
                if path not in anchors:anchors[path]=path.read_text(encoding="utf8")
                assert f'id="{anchor}"' in anchors[path],(f,link)
            links+=1
    report=dict(status="passed",verified_chapters=9,franchise_histories=24,mount_rushmore_evaluations=24,briefing_cards=24,
            selected_game_investigations=317,searchable_cards=len(ledger),career_milestones=mark,readable_feature_articles=8,
            additional_inaugural_feature="../pilot_v1/articles/marroquin.md",links_checked=links,offline_reader_pages=len(render_all()),
            protected_method_sha256=frozen,editorial_cases_checked=["Schuckman and Pittsburgh game 1916","Neuman and Zacate game 9380","Sass game 9381","Reis game 1449","retired Arena","Lynn in both title clinchers","Atlanta Martinez award and game","four Cincinnati eliminations","Rick eight awards and both walk-free no-hitters, in feature_checks.json","six double selections, Chicago, Houston, Philadelphia","24 former-teammate connections","three cutoffs and all divisions"])
    save(ROOT/"evidence/editorial_checks.json",report)
    files=[f for f in sorted(ROOT.rglob("*")) if f.is_file() and f!=ROOT/"manifest.json"]
    assert all("__pycache__" not in f.parts for f in files)
    save(ROOT/"manifest.json",dict(status="Phases Four, Five and Six complete; awaiting final editorial approval",method="frozen edition_v2 / 2.0",
        protected_method_sha256=frozen,pilot_manifest_sha256=digest(PILOT/"manifest.json"),audit_manifest_sha256=digest(AUDIT/"manifest.json"),
        source_register_sha256=digest(AUDIT/"evidence/input_fingerprints.csv"),protected_sources=221,
        foundational_period="1972-1980",separate_extension="1981-08-30",batches=js(ROOT/"progress.json")["batches"],
        validation="evidence/validation.json",editorial="evidence/editorial_checks.json",reader="evidence/reader_check.json",clean_replay="evidence/reproduction.json",
        pending=["creator's final editorial approval"],git_head=subprocess.check_output(["git","rev-parse","HEAD"],encoding="ascii").strip(),
        resources={"clean_replay_seconds":replayed["elapsed_seconds"],"largest_child_working_set_bytes":replayed["peak_child_bytes"]},
        preserved="Raw records, live league, three prior editions, original almanacs, newsroom, command center, website and knowledge base. No publication, commit or push.",
        files=[dict(path=f.relative_to(ROOT).as_posix(),bytes=f.stat().st_size,sha256=digest(f)) for f in files]))
    assert all(digest(ROOT/f["path"])==f["sha256"] for f in js(ROOT/"manifest.json")["files"])
    print(len(files)+1,"files;",links,"local Markdown links;",len(render_all()),"reader pages")
if __name__=="__main__":run()

