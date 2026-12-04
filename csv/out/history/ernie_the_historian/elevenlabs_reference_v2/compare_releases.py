"""Print a document-level upload delta between two verified manifests."""
import argparse
import json
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("before",type=Path)
    p.add_argument("after",type=Path)
    a=p.parse_args()
    docs=lambda f:json.loads(f.read_text(encoding="utf8"))["files"]
    old,new=map(docs,(a.before,a.after))
    for n,data in sorted(new.items()):
        if n not in old:print("ADD",n)
        elif data["sha256"]!=old[n]["sha256"]:print("REPLACE",n)
    for n in sorted(set(old)-set(new)):print("DETACH",n)
if __name__=="__main__":main()

