"""Read the protected ABL foundation and provide collection paths and reproducible helpers."""
import csv
import hashlib
import json
import os
import re
import sys
from collections import defaultdict, Counter
from pathlib import Path
from statistics import mean
from time import perf_counter
from zipfile import ZipFile

EDITION=Path(__file__).resolve().parents[1]
ROOT=Path(os.environ.get("ERNIE_COLLECTION_OUTPUT",str(EDITION))).resolve()
ED=EDITION.parent/"edition_v2"
PILOT=EDITION.parent/"pilot_v1"
AUDIT=EDITION.parent/"audits/2026-11-30_v1"
sys.path.insert(0,str(ED/"research"))
if os.environ.get("ERNIE_REPLAY_DIR"):
    raise ValueError("Unset ERNIE_REPLAY_DIR to read the protected edition")
from events import connect,check_sources,ARCHIVES,digest
from foundation import write_rows
from scoring import batch,MODELS
def js(p):
    return json.loads(p.read_text(encoding="utf8"))
def write(p,body):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+".tmp");tmp.write_text(body,encoding="utf8");tmp.replace(p)
def save(p,obj):
    write(p,json.dumps(obj,ensure_ascii=False,indent=2)+"\n")
def read(p):
    with p.open(encoding="utf-8-sig") as f:return list(csv.DictReader(f))
def md(p,lines):
    write(ROOT/p,"\n".join(lines).rstrip()+"\n")
def ip(n):
    n=int(n);return str(n//3)+("","⅓","⅔")[n%3]
def divkey(c,d):
    return ("nbc","abc")[c]+"-"+("east","central","west")[d]
def groups(db):
    teams=defaultdict(list)
    for t,c,d in db.execute("select team,conf,division from team where year=1980 order by conf,division,team"):
        teams[divkey(c,d)].append(t)
    assert len(teams)==6 and all(len(v)==4 for v in teams.values())
    return teams
def protected():
    signature=check_sources()
    for r in js(ED/"manifest.json")["files"]:
        assert digest(ED/r["path"])==r["sha256"],r["path"]
    return digest(ED/"manifest.json")
def load_boards(kind):
    result=defaultdict(list)
    for p in sorted((ROOT/"boards").glob("*/"+kind+".csv")):
        for r in read(p):result[int(r["team"])].append(r)
    return result
def cityname(s):
    return s.replace("Seatlle","Seattle")

