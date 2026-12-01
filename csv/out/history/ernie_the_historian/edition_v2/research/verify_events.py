"""Independent native game reconstruction using the audited game ledger and separate parsers."""
import csv
import json
import re
from collections import Counter,defaultdict
from zipfile import ZipFile
from events import ARCHIVES,DATA,audit,connect,save

BLOCK=re.compile(rb'<table cellspacing="0" cellpadding="0" class="data sortable".*?</table>(.*?)(?=<table cellspacing="0" cellpadding="0" class="data sortable"|$)',re.S)
def get_detail(notes,heading):
    start=b"<b>"+heading+b": </b>"
    if start not in notes:return {}
    section=notes.split(start,1)[1].split(b"<br>",1)[0].split(b"</td>",1)[0]
    items=re.split(rb'<a href="../players/player_(\d+)\.html">[^<]+</a>',section)
    result={}
    for pid,rest in zip(items[1::2],items[2::2]):
        first=re.match(rb"\s*(\d+)(?:-(\d+))?",rest)
        result[int(pid)]=(int(first[1]),int(first[2] or 0)) if first else (1,0)
    return result

def native(blob,clubs):
    matches=list(BLOCK.finditer(blob))
    assert len(matches)==4
    for idx,m in enumerate(matches):
        lines=m.group().split(b"</table>",1)[0]
        notes=m[1]
        team=clubs[idx%2]
        people=[]
        for tr in lines.split(b"</tr>"):
            pid=re.search(rb'<a href="../players/player_(\d+)\.html">',tr)
            if pid:
                cells=re.findall(rb'<td class="dc">([^<>]*)</td>',tr)
                people.append((int(pid[1]),cells,tr))
        if idx<2:
            x=[get_detail(notes,n) for n in (b"Doubles",b"Triples",b"Home Runs",b"Total Bases")]
            for pid,cells,tr in people:
                ab,h,rbi=map(int,[cells[0],cells[2],cells[3]])
                yield team,pid,"B",[ab,h,rbi]+[d.get(pid,(0,0))[0] for d in x]
        else:
            ins=get_detail(notes,b"Inherited Runners - Scored")
            for i,(pid,cells,tr) in enumerate(people):
                a,b=map(int,cells[0].split(b"."))
                vals=list(map(int,cells[1:6]))
                label=tr.split(b"</a>",1)[1].split(b"</td>",1)[0]
                saved=int(re.search(rb'\b(?:S|SV)\s*\(',label,re.I) is not None)
                yield team,pid,"R" if i else "S",[3*a+b]+vals+[saved,*ins.get(pid,(0,0)),int(len(people)==1)]

def categories(job,x):
    if job=="B":
        ab,h,rbi,d,t,hr,bases=x
        assert bases==h+d+2*t+3*hr
        tests={"multi-HR":hr>1,"cycle":all(i>0 for i in (d,t,hr,h-d-t-hr)),"five RBI":rbi>4,
               "five hits":h>4,"three XBH":sum((d,t,hr))>2,"nine bases":bases>8}
    else:
        outs,h,r,e,w,k,sv,ir,sc,solo=x
        if job=="S":
            score=50+outs+2*max(0,(outs-12)//3)+k-2*h-2*e-2*r-w
            tests={"complete no-hitter":bool(solo and outs>=27 and h==0),
                   "complete shutout":bool(solo and outs>=27 and r==0),"12 strikeouts":k>=12,"game score 80":score>=80}
        else:
            clean=r==sc==0
            tests={"extended scoreless save":bool(clean and sv and outs>=5),"three scoreless innings":clean and outs>=9,
                   "stranded multiple runners":clean and ir>=2 and outs>0}
    return sorted(k for k,v in tests.items() if v)

def check():
    results=[]
    with connect() as db:
        for y in range(1972,1982):
            p=json.loads((DATA/f"games_{y}.json").read_text(encoding="utf8"))
            official={r["gid"]:r for r in db.execute("select * from game where year=? and kind in ('regular','post')",(y,))}
            assert len(official)==p["games"]
            inputs=defaultdict(list)
            if y==1981:
                for kind,filename,split in (("B","players_game_batting","0"),("P","players_game_pitching_stats","1")):
                    for r in audit.raw(filename):
                        gid=int(r["game_id"])
                        if gid not in official or (r["league_id"],r["year"],r["split_id"])!=("200","1981",split):continue
                        job=kind if kind=="B" else "S" if int(r["gs"]) else "R"
                        keys="ab h rbi d t hr" if job=="B" else "outs ha r er bb k s ir irs cg"
                        values=[int(r[k]) for k in keys.split()]
                        if job=="B":values.append(sum(a*b for a,b in zip(values[1:],(1,0,1,2,3))))
                        inputs[gid].append((int(r["team_id"]),int(r["player_id"]),job,values))
            z=ZipFile(ARCHIVES/f"almanac_{y}.zip") if y<1981 else None
            aggregate=defaultdict(lambda:[0,0])
            seen={};line_count=0
            try:
                for gid,g in official.items():
                    rows=native(z.read(g["source"]),[g["away"],g["home"]]) if z else inputs[gid]
                    for team,pid,job,v in rows:
                        line_count+=1
                        tags=categories(job,v)
                        if tags:
                            k=gid,team,pid,job
                            assert k not in seen
                            seen[k]=(v,tags)
                        if g["kind"]=="regular":
                            agg=aggregate[team,pid,job];agg[0]+=1;agg[1]+=bool(tags)
            finally:
                if z:z.close()
            assert seen=={(g,t,i,j):(v,sorted(h)) for g,t,i,j,v,h in p["events"]},y
            assert dict(aggregate)=={(t,i,j):[g,n] for t,i,j,g,n in p["counts"]},y
            results.append(dict(year=y,games=len(official),game_lines=line_count,exceptional_lines=len(seen)))
            print("verified",y,flush=True)
    save(DATA/"event_validation.json",results)
if __name__=="__main__":check()

