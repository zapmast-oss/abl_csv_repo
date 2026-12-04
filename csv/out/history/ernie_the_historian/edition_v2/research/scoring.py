"""Apply the dated amendment to a requested club batch, leaving the pilot read-only."""
import argparse
import csv
from collections import Counter, defaultdict
import json
from statistics import mean
from events import ROOT, PILOT, DATA, connect, save
import boards as old
from foundation import WEIGHTS, write_rows

MODELS=tuple(WEIGHTS)
GATE=(12,22,23)
def awards():
    ledger=defaultdict(list)
    with (PILOT/"evidence/award_code_checks.csv").open(encoding="utf8") as f:
        for e in csv.DictReader(f):
            if e["code"]!="15" or e["individual_check"]!="matched":continue
            text=e["entry"]
            if "Grand Championship Series MVP" in text:points=3
            elif "Conference Championship Series MVP" in text:points=2
            elif "Division Championship Series MVP" in text:points=1
            else: raise ValueError(text)
            ledger[int(e["team"]),int(e["pid"])].append((int(e["year"]),points,int(e["source_row"])))
    return ledger

class Amendment:
    def __init__(self,db):
        self.study=old.Study(db)
        self.seasons=self.study.season_rows(1981,"primary")
        self.awards=awards()
        self.counts={}
        for y in range(1972,1982):
            pkt=json.loads((DATA/f"games_{y}.json").read_text(encoding="utf8"))
            for t,p,j,g,n in pkt["counts"]:self.counts[y,t,p,j]=(g,n)
        self.rarity=self.rate_rows()

    def rate_rows(self):
        items=[]; rates=defaultdict(list); zones=defaultdict(list)
        for row in self.seasons:
            y,t,p=row["k"]; role=row["role"]
            j={"SP":"S","RP":"R"}.get(role,"B")
            games,count=self.counts.get((y,t,p,j),(0,0))
            ref={"S":12,"R":20,"B":40}[j]
            rate=count/games if games else None
            if games:rates[y,role].append(rate)
            pos=next((pos for pos,v in old.POS.items() if v==role),None)
            field=row["field"].get(pos,{})
            outs=3*field.get("ip",0)+field.get("ipf",0)
            zone=field.get("zr",0)*2700/outs if outs>=600 and pos in range(2,10) else None
            if zone is not None:zones[y,role].append(zone)
            items.append((y,t,p,role,j,games,count,ref,rate,outs,zone))
        for values in (*rates.values(),*zones.values()):values.sort()
        result=[]
        for y,t,p,role,j,g,n,ref,rate,outs,zone in items:
            rare=old.shrink(old.percentile(rates[y,role],rate),g,ref) if g else None
            defense=old.shrink(old.percentile(zones[y,role],zone),outs,1800) if zone is not None else None
            result.append((y,t,p,role,g,n,ref,rare,defense,outs))
        return result

    def context(self,end):
        rows=defaultdict(list)
        for y,t,p,role,g,n,ref,rare,defense,outs in self.rarity:
            if y<=end:rows[t,p].append((g,n,ref,rare,defense,outs))
        result={}
        for k,seasons in rows.items():
            weight=tot=field_w=field_tot=0.
            for g,n,ref,rare,defense,outs in seasons:
                if rare is not None:
                    w=min(g/ref,1)
                    tot+=w*rare
                    weight+=w
                if defense is not None:
                    w=min(outs/1800,1)
                    field_tot+=w*defense
                    field_w+=w
            game=tot/weight if weight else 50.
            fld=field_tot/field_w if field_w else None
            values=[(y,v,row) for y,v,row in self.awards.get(k,[]) if y<=end]
            result[k]=(game,fld,sum(x[0] for x in seasons),sum(x[1] for x in seasons),
                       sum(v for y,v,row in values),",".join(str(row) for y,v,row in values))
        return result

    def score(self,end,teams,option="primary",anchors=None):
        # Reuse the unchanged pilot arithmetic and caller-specified club selection.
        previous=old.PILOT
        try:
            old.PILOT=tuple(teams)
            base,refs=self.study.score(end,option if option in old.OPTIONS else "primary",anchors)
        finally:old.PILOT=previous
        context=self.context(end)
        for r in base:
            k=r["team"],r["pid"]
            game,fld,g,n,h,refs_award=context[k]
            regular=game
            if fld is not None and option!="no_field":regular=.8*game+.2*fld
            if option=="old_events":regular=old.percentile(refs[0][r["team"],"events"],r["events"])
            octb=r["october"]
            honor_weight={"no_mvp":0.,"half_mvp":.175,"double_mvp":.70}.get(option,.35)
            credit=(100-octb)*honor_weight*min(h,6)/6
            if h and r["post_exp"]==0:raise ValueError(("MVP with no exposure",k))
            r.update(rarity=game,zone_context=fld,role_games=g,exceptional_games=n,series_value=h,series_source_rows=refs_award,
                     october_credit=credit,regular_impact=regular)
            r["impact"]=regular if option=="without_october" else (regular+octb+credit)/2
            for m,w in WEIGHTS.items():
                known=sum(a for a,c in zip(w,old.NAMES) if r[c] is not None)
                lo=sum(a*r[c]/100 for a,c in zip(w,old.NAMES) if r[c] is not None)
                r[m+"_lo"]=lo;r[m+"_hi"]=lo+100-known
                r[m+"_available"]=lo*100/known;r[m]=lo+(100-known)/2
        for t in teams:
            club=[r for r in base if r["team"]==t]
            for m in MODELS:
                ordered=sorted(club,key=lambda r:(-r[m],-r["raw_value"],r["pid"]))
                for rank,r in enumerate(ordered,1):r[m+"_rank"]=rank
            for r in club:r["top_four_models"]=sum(r[m+"_rank"]<=4 for m in MODELS)
        return sorted(base,key=lambda r:(r["team"],r["balanced_rank"])),refs

def batch(teams,dest):
    dest.mkdir(parents=True,exist_ok=True)
    with connect() as db:
        study=Amendment(db)
        foundation,anchors=study.score(1980,teams)
        write_rows(dest/"foundation.csv",foundation)
        for name,refs in (("extension",None),("frozen",anchors)):
            rows,_=study.score(1981,teams,anchors=refs)
            write_rows(dest/(name+".csv"),rows)
        stress=[]
        for opt in (*old.OPTIONS[1:],"no_mvp","half_mvp","double_mvp","old_events","no_field"):
            rows,_=study.score(1980,teams,opt)
            for r in rows:
                stress.append(dict(test=opt,team=r["team"],pid=r["pid"],balanced=r["balanced"],rank=r["balanced_rank"],raw_value=r["raw_value"]))
        write_rows(dest/"stress.csv",stress)
if __name__=="__main__":
    batch(GATE,ROOT/"gate")

