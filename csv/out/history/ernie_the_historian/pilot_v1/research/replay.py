"""Reproduce this edition in a fresh directory, or resume a matching checkpoint."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from foundation import check_inputs,digest

SCRIPTS=Path(__file__).resolve().parent


def peak_bytes(proc):
    if os.name!="nt":return None
    from ctypes import wintypes
    class Memory(ctypes.Structure):
        _fields_=[("cb",wintypes.DWORD),("faults",wintypes.DWORD)]+[(n,ctypes.c_size_t) for n in
                   ("peak_working_set","working_set","peak_paged","paged","peak_nonpaged","nonpaged","pagefile","peak_pagefile")]
    mem=Memory();mem.cb=ctypes.sizeof(mem)
    ok=ctypes.windll.psapi.GetProcessMemoryInfo(wintypes.HANDLE(int(proc._handle)),ctypes.byref(mem),mem.cb)
    return mem.peak_working_set if ok else None


def main(base):
    base.mkdir(parents=True,exist_ok=True)
    data=base/"data";evidence=base/"evidence";boards=base/"boards"
    sig=hashlib.sha256((check_inputs()+"".join(digest(p) for p in sorted(SCRIPTS.glob("*.py")))).encode()).hexdigest()
    marker=base/"run.json"
    state=json.loads(marker.read_text(encoding="utf8")) if marker.exists() else dict(signature=sig,stages={})
    if state["signature"]!=sig:raise ValueError("Inputs or methods changed. Use a new edition directory.")
    def persist():
        tmp=marker.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(state,indent=2)+"\n",encoding="utf8")
        tmp.replace(marker)
    persist()
    jobs=[("foundation",[data],lambda:[data/"history.sqlite"]),
          ("boards",[data],lambda:sorted(data.glob("*.csv"))),
          ("verify_pilot",[data,evidence],lambda:sorted(p for p in evidence.iterdir() if p.name!="editorial_decisions.csv")),
          ("pilot_tables",[base],lambda:sorted(boards.glob("*.md"))+[evidence/"editorial_decisions.csv"])]
    for stage,args,outputs in jobs:
        if stage in state["stages"]:
            for name,expected in state["stages"][stage]["sha256"].items():
                if digest(base/name)!=expected:raise ValueError(f"Checkpoint content differs: {name}")
            continue
        start=time.perf_counter()
        with subprocess.Popen([sys.executable,"-B","-X","utf8",str(SCRIPTS/(stage+".py")),*map(str,args)]) as proc:
            if proc.wait():raise RuntimeError(stage)
            memory=peak_bytes(proc)
        files=outputs()
        state["stages"][stage]=dict(elapsed_seconds=round(time.perf_counter()-start,3),peak_process_working_set_bytes=memory,
                                    sha256={p.relative_to(base).as_posix():digest(p) for p in files})
        persist()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("new_or_matching_directory",type=Path)
    main(parser.parse_args().new_or_matching_directory)

