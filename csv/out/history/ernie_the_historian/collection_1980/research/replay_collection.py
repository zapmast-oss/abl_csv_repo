"""Replay all analytical stages in an isolated directory and compare with the delivered edition."""
from common import *
import shutil
import subprocess
import uuid
from replay import peak_bytes
STAGES=("divisions","gamebook","facts","collection","connections","indexes","validate")
def run():
    scratch_parent=Path("tmp").resolve()
    scratch_parent.mkdir(parents=True,exist_ok=True)
    scratch=scratch_parent/("ernie-final-"+uuid.uuid4().hex)
    scratch.mkdir()
    assert scratch.resolve().parent==scratch_parent
    try:
        metrics={};start=perf_counter()
        for name in STAGES:
            t=perf_counter()
            with subprocess.Popen([sys.executable,"-B","-X","utf8",str(EDITION/"research"/(name+".py"))],env={**os.environ,"ERNIE_COLLECTION_OUTPUT":str(scratch)}) as process:
                if process.wait():raise ValueError(name)
                metrics[name]={"seconds":round(perf_counter()-t,3),"peak_child_bytes":peak_bytes(process)}
        matches=[]
        for f in sorted(scratch.rglob("*")):
            if not f.is_file():continue
            rel=f.relative_to(scratch);delivered=EDITION/rel
            if f.name=="progress.json":
                x,y=js(f),js(delivered)
                for val in (x,y):
                    for v in val["batches"].values():v.pop("seconds")
                assert x==y
            elif f.name=="validation.json":
                x,y=js(f),js(delivered);x.pop("seconds");y.pop("seconds");assert x==y
            else:assert digest(f)==digest(delivered),str(rel)
            matches.append(rel.as_posix())
        save(EDITION/"evidence/reproduction.json",dict(clean_replay="passed",files_compared=len(matches),verified_files=matches,
             elapsed_seconds=round(perf_counter()-start,3),peak_child_bytes=max(v["peak_child_bytes"] or 0 for v in metrics.values()),stages=metrics,
             timing_exceptions=["progress.json batch seconds","validation.json elapsed seconds"]))
    finally:
        assert scratch.parent==scratch_parent and re.fullmatch("ernie-final-[0-9a-f]{32}",scratch.name)
        shutil.rmtree(scratch)
if __name__=="__main__":run()

