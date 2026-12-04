"""Source paths, validation and formatting for the ABL reference release."""
import csv
import hashlib
import json
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

ROOT=Path(__file__).resolve().parent
HISTORY=ROOT.parent
REPO=HISTORY.parents[3]
COL=HISTORY/"collection_1980"
PILOT=HISTORY/"pilot_v1"
ED=HISTORY/"edition_v2"
OLD=HISTORY/"elevenlabs_knowledge_1980"
AUDIT=HISTORY/"audits/2026-11-30_v1"
ARCHIVES=REPO/"data_raw/ootp_html"
RAW=REPO/"csv/ootp_csv"
CUTOFF="1981-08-30"
FOUNDATION="1980-11-01"
sys.path.insert(0,str(ED/"research"))
sys.path.insert(0,str(COL/"research"))
from verify_events import BLOCK, get_detail, native

def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def read(p):
    return p.read_text(encoding="utf-8-sig")
def js(p):
    return json.loads(read(p))
def raw(p):
    with p.open(encoding="utf-8-sig",newline="") as f:yield from csv.DictReader(f)
def csvout(p,fields,rows):
    with p.open("w",encoding="utf8",newline="") as f:
        w=csv.writer(f,lineterminator="\n");w.writerow(fields);w.writerows(rows)
def save(p,o):
    p.write_text(json.dumps(o,indent=2,ensure_ascii=False)+"\n",encoding="utf8")
def connect():
    db=sqlite3.connect((PILOT/"data/history.sqlite").as_uri()+"?mode=ro&immutable=1",uri=True)
    db.row_factory=sqlite3.Row
    return db
def iso(s):
    return date(*map(int,s.split("-"))).isoformat()
def check_inputs():
    seal=js(COL/"manifest.json")
    for row in seal["files"]:
        p=COL/row["path"];assert p.stat().st_size==row["bytes"] and sha(p)==row["sha256"],p
    for p,key in ((PILOT/"manifest.json","pilot_manifest_sha256"),(ED/"manifest.json","protected_method_sha256"),
                  (AUDIT/"manifest.json","audit_manifest_sha256"),(AUDIT/"evidence/input_fingerprints.csv","source_register_sha256")):
        assert sha(p)==seal[key],p
    for row in js(PILOT/"manifest.json")["files"]:
        assert sha(PILOT/row["path"])==row["sha256"],row["path"]
    registry=list(raw(AUDIT/"evidence/input_fingerprints.csv"))
    for row in registry:
        assert sha(REPO/row["path"])==row["sha256"],row["path"]
    previous=js(OLD/"verification.json")
    for file,row in previous["upload_files"].items():assert sha(OLD/"upload"/file)==row["sha256"],file
    return {"collection_manifest":sha(COL/"manifest.json"), "warehouse":sha(PILOT/"data/history.sqlite"),
            "original_fingerprints":len(registry),"prior_upload_documents":len(previous["upload_files"]),
            "additional_inputs":{n:sha(RAW/(n+".csv")) for n in ("messages","players","players_roster_status","teams","games","games_score","game_logs","players_game_batting","players_game_pitching_stats")}}

def playerlabel(pid,people):
    return f"{people[pid]} (ID {pid})"
def innings(outs):
    return f"{outs//3}.{outs%3}"

