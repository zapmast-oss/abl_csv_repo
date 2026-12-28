"""Trace individual game stories, accumulated hits and standings to their native evidence."""
import json
import re
from collections import Counter,defaultdict
from zipfile import ZipFile
from events import ARCHIVES,DATA,connect,save,text_of
from verify_events import native

# Each named claim is checked against a distinct box, full log, or dated team record.
CASES=[
 (1974,1344,153,"six singles","SINGLE",6),(1978,1572,736,"three-run homer and grand slam","HOME RUN",2),
 (1978,930,736,"two homers including ninth-inning grand slam","HOME RUN",2),
 (1978,1821,8636,"three-hit shutout",None,0),(1976,1786,4705,"inherited bases loaded",None,0),
 (1979,502,7,"inherited bases loaded in eighth",None,0),(1976,9385,4532,"walk-off double","DOUBLE",1),
 (1976,1101,2314,"complete no-hitter",None,0),(1980,691,6729,"complete no-hitter",None,0),
 (1974,509,0,"Philadelphia cycle",None,0),(1978,1351,5044,"Chicago cycle",None,0),
 (1979,1408,196,"Chicago cycle",None,0),(1977,177,4532,"regular-season walk-off single","SINGLE",1)]
def evidence(db,y,gid,pid,what,pattern=None,minimum=0):
    g=db.execute("select * from game where year=? and gid=?",(y,gid)).fetchone()
    with ZipFile(ARCHIVES/f"almanac_{y}.zip") as z:
        box=z.read(g["source"])
        path=f"almanac_{y}/game_logs/log_{gid}.html";log=z.read(path)
    allrows=[text_of(r) for r in re.findall(rb"<tr\b[^>]*>(.*?)</tr>",log,re.S)]
    name=db.execute("select name from person where pid=?",(pid,)).fetchone()[0] if pid else None
    player_lines=[(t,p,j,v) for t,p,j,v in native(box,[g["away"],g["home"]]) if p==pid]
    if not pid:
        player_lines=[(t,p,j,v) for t,p,j,v in native(box,[g["away"],g["home"]]) if j=="B" and min(v[1]-sum(v[3:6]),*v[3:6])>0]
        assert len(player_lines)==1
        pid=player_lines[0][1]; name=db.execute("select name from person where pid=?",(pid,)).fetchone()[0]
    assert player_lines
    snippets=[]
    for i,r in enumerate(allrows):
        if re.match(r"(Batting|Pinch Hitting): \w+ "+re.escape(name)+r"\s",r) or re.match(r"Pitching: \w+ "+re.escape(name)+r"$",r):
            inning=next((x for x in reversed(allrows[:i]) if re.fullmatch(r"(TOP|BOTTOM) OF THE \d+\w*",x)),"")
            snippets.append([inning,r])
            if r.startswith("Pitching:"):snippets.extend([["entry",s] for s in allrows[i+1:i+3]])
    if pattern:assert sum(pattern in s for _,s in snippets)>=minimum
    tail=[r for r in allrows if r and not r.startswith("Monday,") and not "OOTP Baseball" in r][-4:]
    if (y,gid)==(1974,1344):assert player_lines[0][-1][:2]==[6,6]
    if (y,gid)==(1978,1572):assert player_lines[0][-1][2]==7 and any("GRAND SLAM" in s for _,s in snippets)
    if (y,gid)==(1978,930):assert any(i=="TOP OF THE 9TH" and "GRAND SLAM" in s for i,s in snippets)
    if (y,gid)==(1978,1821):assert any(j=="S" and v[:6]==[27,3,0,0,0,10] for _,_,j,v in player_lines)
    if (y,gid) in ((1979,502),(1976,1786)):assert any(j=="R" and v[7:9]==[3,0] for _,_,j,v in player_lines)
    if what.startswith("complete no-hitter"):assert any(j=="S" and v[0]>=27 and v[1]==0 and v[4]>0 and v[-1] for _,_,j,v in player_lines)
    if "cycle" in what:assert any(j=="B" and min(v[1]-sum(v[3:6]),*v[3:6])>0 for _,_,j,v in player_lines)
    if "walk-off" in what:assert any(name in v and pattern in v for v in tail) and g["hr"]==g["ar"]+1
    return dict(year=y,gid=gid,day=g["day"],club_player_lines=player_lines,name=name,claim=what,competition=g["kind"],
            away=g["away"],home=g["home"],away_runs=g["ar"],home_runs=g["hr"],archive=f"data_raw/ootp_html/almanac_{y}.zip",box=g["source"],log=path,player_plays=snippets,end=tail)

def milestones(db):
    total=0;out=[]
    for y in range(1972,1976):
        season=0
        with ZipFile(ARCHIVES/f"almanac_{y}.zip") as z:
            for g in db.execute("select * from game where year=? and kind='regular' and 22 in (away,home) order by day,gid",(y,)):
                h=sum(v[1] for t,p,j,v in native(z.read(g["source"]),[g["away"],g["home"]]) if (t,p,j)==(22,153,"B"))
                if season<200<=season+h or total<500<=total+h:
                    out.append(dict(year=y,day=g["day"],game=g["gid"],season_before=season,season_after=season+h,club_before=total,club_after=total+h,box=g["source"]))
                season+=h;total+=h
            assert season==db.execute("select sum(h) from batting where year=? and team=22 and pid=153 and kind='regular'",(y,)).fetchone()[0]
    assert total==508 and len(out)==2
    return out

def clinches(db):
    output=[]
    for y in range(1972,1981):
        ts=list(db.execute("select * from team where year=?",(y,)));stand={t["team"]:t for t in ts}
        dates=defaultdict(list)
        for g in db.execute("select * from game where year=? and kind='regular' order by day,gid",(y,)):dates[g["day"]].append(g)
        wl=defaultdict(Counter);marked=set()
        for day,group in dates.items():
            for g in group:
                w,l=(g["away"],g["home"]) if g["ar"]>g["hr"] else (g["home"],g["away"])
                wl[w]["w"]+=1;wl[l]["l"]+=1
            for t in (12,22,23):
                tm=stand[t]
                if t in marked or tm["place"]!=1:continue
                rivals=[r["team"] for r in ts if r["team"]!=t and (r["conf"],r["division"])==(tm["conf"],tm["division"])]
                ceiling=max(stand[i]["g"]-wl[i]["l"] for i in rivals)
                if wl[t]["w"]>ceiling:
                    output.append(dict(year=y,team=t,day=day,wins=wl[t]["w"],highest_remaining_rival_ceiling=ceiling,
                        division_games=[g["gid"] for g in group if {g["away"],g["home"]}&set([t]+rivals)]))
                    marked.add(t)
    return output

def run():
    with connect() as db:
        games=[evidence(db,*case) for case in CASES]
        marks=milestones(db)
        for m in marks:games.append(evidence(db,m["year"],m["game"],153,"hit-count crossing"))
        gate={"games":games,"schuckman_milestones":marks,"earliest_date_strict_division_lead":clinches(db)}
        save(DATA/"story_checks.json",gate)
if __name__=="__main__":run()

