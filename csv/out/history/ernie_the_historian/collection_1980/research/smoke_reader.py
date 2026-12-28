"""Optional Windows browser check of the local catalog and deep links using a fresh profile."""
import argparse
import os
import re
import shutil
import subprocess
import uuid
from html.parser import HTMLParser
from common import EDITION,save
from pathlib import Path

class Visible(HTMLParser):
    def __init__(self):
        super().__init__()
        self.values={};self.active=[];self.text={};self.suppressed=False
    def handle_starttag(self,tag,attrs):
        a=dict(attrs);key=a.get("id","")
        if key:self.values[key]=a
        if tag in ("h1","h2") or key=="status":self.active.append([tag,key or tag,""])
        if tag in ("script","style"):self.suppressed=True
    def handle_data(self,d):
        if self.active and not self.suppressed:self.active[-1][2]+=d
    def handle_endtag(self,tag):
        if self.active and self.active[-1][0]==tag:
            _,k,v=self.active.pop();self.text.setdefault(k,[]).append(v)
        if tag in ("script","style"):self.suppressed=False

def run(browser):
    base=Path("tmp").resolve();base.mkdir(exist_ok=True)
    temp=base/("ernie-browser-"+uuid.uuid4().hex);temp.mkdir()
    cases={}
    try:
        flags=["--headless","--disable-gpu","--disable-background-networking","--disable-component-update","--disable-extensions","--no-first-run","--no-default-browser-check","--disable-sync","--user-data-dir="+str(temp),"--dump-dom"]
        for suffix in ("?q=Marroquin&kind=Discovery","?q=zznobodyABLplayer","#read/games/1975.md!game-1916","#read/INTRODUCTION.md","#read/franchises/hou.md"):
            proc=subprocess.run([str(browser),*flags,(EDITION/"browse.html").as_uri()+suffix],capture_output=True,timeout=45,creationflags=subprocess.CREATE_NO_WINDOW)
            if not proc.stdout:raise RuntimeError((proc.returncode,proc.stderr.decode("utf8","replace")[-400:]))
            ui=Visible();ui.feed(proc.stdout.decode("utf8","replace"))
            if suffix.startswith("?"):
                assert "hidden" not in ui.values["searchPanel"]
                if "Marroquin" in suffix:assert any("Marroquin" in s for s in ui.text["h2"])
                else:assert ui.text["status"]==["0 results · 0 shown"]
                cases[suffix]=ui.text["status"]
            else:
                assert "hidden" not in ui.values["readerPanel"] and "hidden" in ui.values["searchPanel"]
                if "1916" in suffix:assert "game-1916" in ui.values
                assert len(ui.text["h1"])>=2
                cases[suffix]=ui.text["h1"][-1]
        save(EDITION/"evidence/reader_check.json",dict(status="passed",browser=browser.name,routes=cases))
    finally:
        assert temp.resolve().parent==base and re.fullmatch("ernie-browser-[0-9a-f]{32}",temp.name)
        shutil.rmtree(temp,ignore_errors=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("browser",type=Path);run(p.parse_args().browser)

