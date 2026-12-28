"""Checkpoint this edition or verify an isolated clean replay against all analytical outputs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from events import EDITION,PILOT,check_sources,digest,save
from replay import peak_bytes

CODE=EDITION/"research"
STAGES={
 "events":["evidence/games_*.json"],
 "scoring":["gate/foundation.csv","gate/extension.csv","gate/frozen.csv","gate/stress.csv"],
 "verify_events":["evidence/event_validation.json"],
 "verify_scores":["evidence/score_validation.json","gate/candidate_changes.csv","gate/fairness.csv"],
 "pa_sensitivity":["evidence/1981_pa_sensitivity.json"],
 "story_checks":["evidence/story_checks.json"],
 "tables":["gate/decisions.csv","gate/chicago.md","gate/philadelphia.md","gate/houston.md"]
}
def build(dest):
    pilot_hash=check_sources()
    signature=hashlib.sha256((pilot_hash+"".join(digest(p) for p in sorted(CODE.glob("*.py")))).encode()).hexdigest()
    marker=dest/"run.json"
    paths=lambda pats:sorted(p for pattern in pats for p in dest.glob(pattern))
    state=json.loads(marker.read_text(encoding="utf8")) if marker.exists() else dict(method="2.0",signature=signature,pilot_manifest_sha256=pilot_hash,
             scope="method amendment and pilot review",completed={},pending=list(STAGES))
    assert state["signature"]==signature,"Use a new version for a changed verified release."
    save(marker,state)
    for name,patterns in STAGES.items():
        if name in state["completed"]:
            for file,sha in state["completed"][name]["sha256"].items():assert digest(dest/file)==sha,file
            continue
        start=time.perf_counter()
        with subprocess.Popen([sys.executable,"-B","-X","utf8",str(CODE/(name+".py"))],env={**os.environ,"ERNIE_REPLAY_DIR":str(dest)}) as proc:
            if proc.wait():raise RuntimeError(name)
            mem=peak_bytes(proc)
        files=paths(patterns)
        assert len(files)==(10 if name=="events" else len(patterns)),name
        state["completed"][name]=dict(wall_seconds=round(time.perf_counter()-start,3),peak_working_set_bytes=mem,
                                     sha256={p.relative_to(dest).as_posix():digest(p) for p in files})
        state["pending"].remove(name)
        save(marker,state)
    return state

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--verify-fresh",action="store_true")
    args=ap.parse_args()
    delivered=build(EDITION)
    if args.verify_fresh:
        with tempfile.TemporaryDirectory(prefix="ernie-amendment-") as d:
            start=time.perf_counter()
            new=build(Path(d))
            wall=time.perf_counter()-start
            for k in STAGES:assert new["completed"][k]["sha256"]==delivered["completed"][k]["sha256"],k
            save(EDITION/"evidence/reproduction.json",dict(all_analytical_files_byte_identical=True,
                checked_files=sum(len(r["sha256"]) for r in new["completed"].values()),fresh_wall_seconds=round(wall,3),
                peak_child_working_set_bytes=max(r["peak_working_set_bytes"] or 0 for r in new["completed"].values()),
                stages={k:{f:v for f,v in r.items() if f!="sha256"} for k,r in new["completed"].items()}))
if __name__=="__main__":main()

