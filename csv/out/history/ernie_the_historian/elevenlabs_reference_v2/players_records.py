"""Create career, season, award and roster records from the validated player data."""
from fractions import Fraction
from html import unescape
from reference_common import *

BATTING={"g":"G","gs":"GS","pa":"PA","ab":"AB","h":"H","d":"2B","t":"3B","hr":"HR","r":"R","rbi":"RBI","bb":"BB","ibb":"IBB",
         "k":"SO","hp":"HBP","sh":"SH","sf":"SF","ci":"CI","sb":"SB","cs":"CS","gdp":"GDP","ubr":"UBR","wpa":"WPA","war":"WAR"}
PITCHING={"g":"G","gs":"GS","w":"W","l":"L","s":"SV","outs":"IP","bf":"BF","ab":"AB faced","ha":"H allowed","hra":"HR allowed",
          "er":"ER","r":"R allowed","bb":"BB allowed","k":"SO","hp":"HBP","cg":"CG","sho":"SHO","hld":"HLD",
          "ir":"IR","irs":"IRS","wpa":"WPA","war":"WAR","ra9war":"RA9-WAR"}
FIELD={"g":"G","gs":"GS","outs":"IP","tc":"TC","po":"PO","a":"A","e":"E","dp":"DP","pb":"PB","sba":"SB allowed",
       "rto":"Runners thrown out","zr":"ZR","framing":"Framing","arm":"Arm"}
POSITIONS=dict(enumerate(("P","C","1B","2B","3B","SS","LF","CF","RF","DH"),1))
AWARDS={4:"Conference Pitcher of the Year",5:"Conference MVP",6:"Conference Rookie of the Year",7:"Golden Glove",9:"All-Star",
        11:"Toby Harrah positional honor",13:"Conference Reliever of the Year"}
EXTRA={
    "batting":{"pitches_seen":"Pitches seen"},
    "pitching":{"tb":"Total bases allowed","rs":"Run support","gb":"Ground balls","fb":"Fly balls","pi":"Pitches",
        "sa":"Native SA","da":"Native DA","sh":"SH allowed","sf":"SF allowed","ta":"Native TA",
        "bk":"Balks","ci":"CI","iw":"Intentional walks","wp":"Wild pitches","gf":"Games finished","dp":"DP",
        "qs":"Quality starts","svo":"Native SVO","bs":"Blown saves","ra":"Native RA","sb":"SB allowed",
        "cs":"CS","sd":"Shutdowns","md":"Meltdowns"},
    "fielding":{"er":"Native ER","tp":"Triple plays","plays":"Plays","plays_base":"Native plays_base","roe":"ROE",
        **{f"opps_{i}":f"Native opportunities {i}" for i in range(6)},
        **{f"opps_made_{i}":f"Native opportunities made {i}" for i in range(6)}}
}
# The native event copy is required for the series labels in the awards ledger.
def award_index(db):
    result=defaultdict(list)
    for r in db.execute("select * from award where finish=1 and code in (4,5,6,7,9,11,13) order by year,source_row"):
        y,t,pid,code=r["year"],r["team"],r["pid"],r["code"]
        result[pid].append((y,t,AWARDS[code]))
    for r in raw(PILOT/"evidence/award_code_checks.csv"):
        if r["code"]=="15" and r["individual_check"]=="matched":
            title="Grand Series MVP" if "Grand Championship Series" in r["entry"] else (
                "Conference Championship Series MVP" if "Conference Championship Series" in r["entry"] else "Division Championship Series MVP")
            result[int(r["pid"])].append((int(r["year"]),int(r["team"]),title))
    return result

def data(db):
    # Sum at native player/year/competition grain after retaining all team stints.
    tables={}
    career={}
    for fam,cols in (("batting",BATTING),("pitching",PITCHING)):
        fields=",".join(f"sum({k}) {k}" for k in cols)
        tables[fam]=[dict(r) for r in db.execute(f"select year,pid,kind,{fields} from {fam} group by year,pid,kind order by year,pid,kind")]
        career[fam]={}
        for scope,maxyear in (("1980",1980),("1981",1981)):
            career[fam][scope]={(r["kind"],r["pid"]):dict(r) for r in db.execute(f"select pid,kind,{fields} from {fam} where year<=? group by pid,kind",(maxyear,))}
    field=defaultdict(list)
    cols=",".join(f"sum({k}) {k}" for k in FIELD if k!="outs")
    for scope,rule in (("1980","year<=1980"),("1981","year=1981")):
        for r in db.execute(f"select pid,position,sum(3*ip+ipf) outs,{cols} from fielding where kind='regular' and {rule} group by pid,position order by position"):
            field[scope,r["pid"]].append(dict(r))
    return tables,career,field

def rates(r,family):
    a=lambda k:r[k] or 0
    def frac(n,d):return Fraction(n,d) if d else None
    if family=="batting":
        obp=frac(a("h")+a("bb")+a("hp"),a("ab")+a("bb")+a("hp")+a("sf"))
        slg=frac(a("h")+a("d")+2*a("t")+3*a("hr"),a("ab"))
        return {"AVG":frac(a("h"),a("ab")),"OBP":obp,"SLG":slg,"OPS":obp+slg if obp is not None and slg is not None else None}
    return {"ERA":frac(27*a("er"),a("outs")),"WHIP":frac(3*(a("bb")+a("ha")),a("outs")),
            "K/9":frac(27*a("k"),a("outs")),"Win percentage":frac(a("w"),a("w")+a("l"))}

def display(x,name):
    if x is None:return "unknown"
    if name=="IP":return innings(x)
    if isinstance(x,Fraction):return f"{float(x):.3f}" if name in ("AVG","OBP","SLG","OPS","Win percentage") else f"{float(x):.2f}"
    if isinstance(x,float):return f"{x:.3f}".rstrip("0").rstrip(".")
    return f"{x:,}"

def statline(row,family):
    cols=BATTING if family=="batting" else PITCHING
    vals=[f"{label} {display(row[k],label)}" for k,label in cols.items()]
    vals.extend(f"{label} {display(v,label)}" for label,v in rates(row,family).items())
    return " · ".join(vals)

def supplemental(db):
    """Join the extra native counting columns to the independently validated stint identities."""
    result=defaultdict(Counter)
    for fam,fields in EXTRA.items():
        keys={r["source_row"]:(r["year"],r["team"],r["pid"],r["kind"],r["stint"],r["position"] if fam=="fielding" else 0)
              for r in db.execute(f"select * from {fam}")}
        for line,r in enumerate(raw(RAW/f"players_career_{fam}_stats.csv"),1):
            if line not in keys:continue
            y,t,p,k,stint,pos=keys.pop(line)
            assert (y,t,p)==tuple(int(r[f]) for f in ("year","team_id","player_id"))
            assert (r["league_id"],r["game_id"] if "game_id" in r else "0")==("200","0")
            if fam=="fielding":
                assert r["split_id"]=="0" and int(r["position"])==pos
            else:
                assert int(r["stint"])==stint and r["split_id"]==("1" if k=="regular" else "21")
            values={f:int(r[f]) for f in fields if r[f].strip()}
            result["1980" if y<=1980 else "1981",fam,k,p,pos].update(values)
        assert not keys,fam
    return result

COUNT_RECORDS={
    "batting":{"g":"Games played","pa":"Plate appearances","ab":"At-bats","h":"Hits","d":"Doubles","t":"Triples",
       "hr":"Home runs","r":"Runs scored","rbi":"Runs batted in","bb":"Walks","sb":"Stolen bases","tb":"Total bases","war":"Batting WAR"},
    "pitching":{"g":"Pitching appearances","gs":"Games started","w":"Wins","s":"Saves","outs":"Innings pitched","k":"Strikeouts",
       "cg":"Complete games","sho":"Shutouts","hld":"Holds","war":"Pitching WAR","ra9war":"RA9 pitching WAR"}
}

def ranking_rows(tables,career,scope):
    last=int(scope);rows=[]
    for family,stats in COUNT_RECORDS.items():
        for kind in ("regular","post"):
            groups={"Career":[r for (k,_),r in career[family][scope].items() if k==kind],
                    "Single season":[r for r in tables[family] if r["kind"]==kind and r["year"]<=last]}
            for level,group in groups.items():
                for k,label in stats.items():
                    order=sorted(((r["h"]+r["d"]+2*r["t"]+3*r["hr"] if k=="tb" else r[k],r) for r in group
                                  if k=="tb" or r[k] is not None),key=lambda t:(-t[0],t[1]["pid"],t[1].get("year",0)))
                    if order and order[0][0]>0:rows.append((family,kind,level,label,order))
                for name in rates(group[0],family) if group else ():
                    pairs=[]
                    for r in group:
                        if level=="Career":minimum=((1000,1500) if kind=="regular" else (50,90))
                        elif kind=="post":minimum=(25,30)
                        else:minimum=(407,393) if r["year"]==1981 else (503,486)
                        if family=="batting" and r["pa"]<minimum[0] or family=="pitching" and r["outs"]<minimum[1]:continue
                        if name=="Win percentage" and r["w"]+r["l"]<(50 if level=="Career" and kind=="regular" else 10 if kind=="regular" else 3):continue
                        rate=rates(r,family)[name]
                        if rate is not None:pairs.append((rate,r))
                    order=sorted(pairs,key=lambda t:((1 if name in ("ERA","WHIP") else -1)*t[0],t[1]["pid"],t[1].get("year",0)))
                    if order:rows.append((family,kind,level,name,order))
    return rows

def status(db,people,latest):
    players={int(r["player_id"]):r for r in raw(RAW/"players.csv") if int(r["player_id"]) in people}
    teams={int(r["team_id"]):r["name"].strip()+" "+r["nickname"].strip() for r in raw(RAW/"teams.csv")}
    roster={int(r["player_id"]):r for r in raw(RAW/"players_roster_status.csv") if int(r["player_id"]) in people}
    evidence=defaultdict(list)
    for r in raw(RAW/"messages.csv"):
        p=int(r["player_id_0"])
        if p not in people or not re.search(r"\bretir(?:e[sd]?|ement|ing)\b",r["subject"],re.I) or iso(r["date"])>CUTOFF:continue
        day=iso(r["date"])
        body=" ".join(unescape(re.sub("<[^>]+>"," ",r["body"])).replace("\\n"," ").split())
        future=bool(re.search(r"will retire|at (?:the )?(?:end|conclusion) of (?:the )?season|last (?:year|season)|plans to retire|will be retiring|to retire at",body,re.I))
        today=bool(re.search(r"\b(?:retired (?:from [a-z ]{1,40} )?(?:today|effective immediately)|(?:today|has officially) retired\b)",body,re.I))
        effective=day if today and not future and players[p]["retired"]=="1" and latest.get(str(p),["2099"])[0]<=day else ""
        evidence[p].append([day,r["message_id"],r["subject"],"future timing in body" if future else "retirement report",effective])
    results={}
    for p,r in players.items():
        t,league=int(r["team_id"]),int(r["league_id"])
        a=roster.get(p)
        active=bool(a and a["league_id"]=="200" and a["is_active"]=="1" and 1<=int(a["team_id"])<=24)
        status="Retired at capture" if r["retired"]=="1" else "Active ABL roster at capture" if active else "Free agent at capture" if r["free_agent"]=="1" else "Affiliated outside active ABL roster" if t in teams else "Active status unconfirmed"
        assert not (active and r["retired"]=="1"),p
        flags=[label for k,label in (("is_on_secondary","secondary roster"),("is_on_dl","injured list"),("is_on_dl60","60-day injured list"),("designated_for_assignment","designated for assignment")) if a and a.get(k)=="1"]
        results[p]=dict(status=status,team=teams.get(t,""),team_id=t,league_id=league,flags=flags,reports=sorted(evidence[p]),last=latest.get(str(p)))
    return results

