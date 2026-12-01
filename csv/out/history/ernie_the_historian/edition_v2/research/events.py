"""Extract game evidence by official ID. Run with python -B from the repository root."""
import csv
import hashlib
import json
import os
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from html import unescape
from pathlib import Path
from zipfile import ZipFile

EDITION = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("ERNIE_REPLAY_DIR", str(EDITION))).resolve()
PILOT = EDITION.parent / "pilot_v1"
AUDIT = EDITION.parent / "audits/2026-11-30_v1"
sys.path.insert(0, str(PILOT / "research"))
from foundation import audit, digest

DATA = ROOT / "evidence"
ARCHIVES = Path("data_raw/ootp_html")
TABLE = re.compile(rb'<table[^>]*class="data sortable"[^>]*>')
ROW = re.compile(rb'<tr\b[^>]*>(.*?)</tr>', re.S)
CELL = re.compile(rb'<td class="dc">([^<]*)</td>')
PLAYER = re.compile(rb'players/player_(\d+)\.html[^>]*>[^<]*</a>')
DETAIL = re.compile(rb'<b>([^<>]+): </b>(.*?)(?=<br>|</td>|$)', re.S)
LINKVALUE = re.compile(rb'players/player_(\d+)\.html[^>]*>[^<]*</a>\s*(\d+)?(?:-(\d+))?')
VERSION = "2.0"
def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)

def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(compact(obj) + "\n", encoding="utf8")
    tmp.replace(path)

def connect():
    c = sqlite3.connect((PILOT/"data/history.sqlite").as_uri()+"?mode=ro&immutable=1",uri=True)
    c.row_factory = sqlite3.Row
    return c

def check_sources():
    manifest = json.loads((PILOT/"manifest.json").read_text(encoding="utf8"))
    for entry in manifest["files"]:
        assert digest(PILOT/entry["path"]) == entry["sha256"], entry["path"]
    assert digest(AUDIT/"manifest.json")==manifest["protected_audit_manifest_sha256"]
    audit_manifest=json.loads((AUDIT/"manifest.json").read_text(encoding="utf8"))
    for entry in audit_manifest["artifacts"]:
        assert digest(AUDIT.parents[1]/entry["path"])==entry["sha256"],entry["path"]
    fp=AUDIT/"evidence/input_fingerprints.csv"
    assert digest(fp)==manifest["input_manifest_sha256"]
    for entry in csv.DictReader(fp.open(encoding="utf8")):
        assert digest(Path(entry["path"]))==entry["sha256"],entry["path"]
    for entry in manifest["additional_raw_evidence"]:
        assert digest(Path(entry["file"]))==entry["sha256"]
    return digest(PILOT/"manifest.json")

def text_of(value):
    return " ".join(unescape(re.sub(r"<[^>]+>", " ", value.decode("utf8","replace"))).split())

def members(section, key):
    return {int(p):(int(a or 1),int(b or 0)) for p,a,b in LINKVALUE.findall(section.get(key,b""))}

def extract_box(blob,game):
    blocks=TABLE.split(blob)
    assert len(blocks)==5, game["gid"]
    lines=[]
    for idx,block in enumerate(blocks[1:]):
        table,tail=block.split(b"</table>",1)
        team=game["away" if idx%2==0 else "home"]
        details=dict(DETAIL.findall(tail))
        players=[(PLAYER.search(row),row) for row in ROW.findall(table) if PLAYER.search(row)]
        if idx<2:
            extra=[members(details,k) for k in (b"Doubles",b"Triples",b"Home Runs")]
            totals=members(details,b"Total Bases")
        else:
            inh=members(details,b"Inherited Runners - Scored")
        for n,(match,row) in enumerate(players):
            pid=int(match[1])
            fields=CELL.findall(row)
            if idx<2:
                ab,r,h,rbi,bb,k=map(int,fields[:6])
                d,t,hr=[dct.get(pid,(0,0))[0] for dct in extra]
                tb=h+d+2*t+3*hr
                assert tb==totals.get(pid,(0,0))[0],(game["year"],game["gid"],pid,tb,totals.get(pid))
                lines.append((team,pid,"B",[ab,h,rbi,d,t,hr,tb]))
            else:
                whole,frac=map(int,fields[0].split(b"."))
                ha,r,er,bb,k=map(int,fields[1:6])
                outs=3*whole+frac
                note=row[match.end():].split(b"</td>",1)[0]
                sv=int(bool(re.search(rb'\bS(?:V)?\s*\(',note,re.I)))
                ir,irs=inh.get(pid,(0,0))
                lines.append((team,pid,"S" if n==0 else "R",[outs,ha,r,er,bb,k,sv,ir,irs,int(len(players)==1)]))
    # Native notes and ledes supply leads. Attribution of a decisive hit requires its game log.
    recap=re.search(rb'<!--RECAP_TEXT_START-->(.*?)<!--RECAP_TEXT_END-->',blob,re.S)
    notes=re.search(rb'<b>Special Notes: </b>(.*?)(?:</td>|</table>)',blob,re.S)
    words=text_of(recap[1]) if recap else ""
    special=text_of(notes[1]) if notes else ""
    context={}
    if re.search(r'walk.off|game.ending|winning run in the bottom',words,re.I): context["walkoff_lead"]=words
    if re.search(r'\brecord\b|\bmilestone\b|\bperfect game\b|\bno.hitter\b',special,re.I): context["native_note"]=special
    return lines,context

def current_lines(db):
    games={r["gid"]:r for r in db.execute("select * from game where year=1981 and kind='regular'")}
    bygame=defaultdict(list)
    for family,name in (("B","players_game_batting"),("P","players_game_pitching_stats")):
        for r in audit.raw(name):
            gid=int(r["game_id"])
            if gid not in games or r["year"]!="1981" or r["league_id"]!="200" or r["split_id"]!=("0" if family=="B" else "1"):continue
            t,p=int(r["team_id"]),int(r["player_id"])
            if family=="B":
                vals=[int(r[k]) for k in ("ab","h","rbi","d","t","hr")]
                vals.append(vals[1]+vals[3]+2*vals[4]+3*vals[5])
                job="B"
            else:
                vals=[int(r[k]) for k in ("outs","ha","r","er","bb","k","s","ir","irs","cg")]
                job="S" if int(r["gs"]) else "R"
            bygame[gid].append((t,p,job,vals))
    return bygame

def flags(job,v):
    if job=="B":
        ab,h,rbi,d,t,hr,tb=v
        return [s for ok,s in ((h>=5,"five hits"),(hr>=2,"multi-HR"),(min(h-d-t-hr,d,t,hr)>0,"cycle"),
                 (rbi>=5,"five RBI"),(tb>=9,"nine bases"),(d+t+hr>=3,"three XBH")) if ok]
    outs,ha,r,er,bb,k,sv,ir,irs,cg=v
    if job=="S":
        gs=50+outs+2*max(0,outs//3-4)+k-2*ha-4*er-2*(r-er)-bb
        return [s for ok,s in ((cg and outs>=27 and ha==0,"complete no-hitter"),(cg and r==0 and outs>=27,"complete shutout"),(k>=12,"12 strikeouts"),(gs>=80,"game score 80")) if ok]
    if r or irs:
        return []
    return [s for ok,s in ((sv and outs>=5,"extended scoreless save"),(outs>=9,"three scoreless innings"),(ir>=2 and outs>0,"stranded multiple runners")) if ok]

def year_packet(db,year):
    games=list(db.execute("select * from game where year=? and kind in ('regular','post') order by day,gid",(year,)))
    stats=defaultdict(Counter); sums=defaultdict(Counter); events=[]; contexts=[]
    z=ZipFile(ARCHIVES/f"almanac_{year}.zip") if year<1981 else None
    current=None if z else current_lines(db)
    try:
        for g in games:
            lines,context=extract_box(z.read(g["source"]),g) if z else (current[g["gid"]],{})
            if context:contexts.append([g["gid"],context])
            for team,p,job,v in lines:
                hits=flags(job,v)
                if hits:events.append([g["gid"],team,p,job,v,hits])
                if g["kind"]=="regular":
                    k=team,p,job
                    stats[k]["games"]+=1
                    stats[k]["exceptional"]+=bool(hits)
                if job=="B":
                    sums[g["kind"],team,p,"B"].update(dict(zip(("ab","h","rbi","d","t","hr"),v[:6])))
                else:
                    sums[g["kind"],team,p,"P"].update(dict(zip(("outs","ha","r","er","bb","k","s","ir","irs"),v[:9])))
    finally:
        if z:z.close()
    # Test every parsed offensive extra-base and pitching relief outcome against the native career stints.
    for fam,job,cols in (("batting","B","ab h rbi d t hr"),("pitching","P","outs ha r er bb k s ir irs")):
        fields=cols.split()
        query="select kind,team,pid,"+",".join("sum("+f+")" for f in fields)+" from "+fam+" where year=? group by 1,2,3"
        expected={(r[0],r[1],r[2]):list(r)[3:] for r in db.execute(query,(year,))}
        seen={k[:3]:[v[f] for f in fields] for k,v in sums.items() if k[3]==job}
        for k in expected.keys()|seen.keys():
            assert expected.get(k,[0]*len(fields))==seen.get(k,[0]*len(fields)),(year,fam,k,fields,expected.get(k),seen.get(k))
    return dict(year=year,games=len(games),counts=[[t,p,j,v["games"],v["exceptional"]] for (t,p,j),v in sorted(stats.items())],events=events,context=contexts)

def run():
    signature = check_sources()+digest(Path(__file__))
    with connect() as db:
        for y in range(1972,1982):
            dest=DATA/f"games_{y}.json"
            if dest.exists() and json.loads(dest.read_text(encoding="utf8")).get("signature")==signature:continue
            packet=year_packet(db,y)
            packet["signature"]=signature
            save(dest,packet)
            print(y,packet["games"],len(packet["events"]),flush=True)
if __name__=="__main__":
    run()

