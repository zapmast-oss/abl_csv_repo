"""Render review boards from the verified exports."""
from collections import Counter
from pathlib import Path
from events import ROOT,PILOT
from verify_scores import MODELS,read
from foundation import write_rows

TEAMS={"12":("Chicago Fire","chicago"),"22":("Philadelphia Fury","philadelphia"),"23":("Houston Mavericks","houston")}
VOTES={"12":[8025,196,995,31],"22":[4940,6140,122,736],"23":[19,5828,4532,7]}
OLD={"12":{196,31,995,8025},"22":{4940,6140,153,122},"23":{5828,2383,19,4532}}
def run():
    directory=ROOT/"gate"
    foundation=read(directory/"foundation.csv")
    old={(r["team"],r["pid"]):r for r in read(PILOT/"data/foundation_1980_boards.csv")}
    stress=read(directory/"stress.csv")
    current=read(directory/"extension.csv");frozen=read(directory/"frozen.csv")
    ledger=[]
    for t,(name,file) in TEAMS.items():
        rows=[r for r in foundation if r["team"]==t]
        lines=[f"# {name} candidate review","","Through the conclusion of 1980. B, G, L and P give ranks under balanced evaluation, statistical greatness, franchise legacy and peak dominance. The available-weight score and missing-evidence bounds for each candidate are in the complete board.","",
              "| Candidate | Role | Pilot B | Amended B / G / L / P | Score | Models selecting |",
              "|---|---|---:|---|---:|---:|"]
        for r in rows[:14]:
            o=old[t,r["pid"]];ranks=" / ".join(r[m+"_rank"] for m in MODELS)
            lines.append(f"| {r['name']} | {r['role']} | {o['balanced_rank']} | {ranks} | {float(r['balanced']):.3f} | {r['top_four_models']} |")
        lines+=["","## What changed at the boundary","",
                "| Model | Pilot top four | Amended top four |","|---|---|---|"]
        for m in MODELS:
            def group(items):
                return ", ".join(r["name"] for r in sorted(items,key=lambda r:int(r[m+"_rank"]))[:4])
            lines.append(f"| {m.title()} | {group([old[t,r['pid']] for r in rows])} | {group(rows)} |")
        lines+=["","## Tests of individual assumptions","","Each row lists the four highest balanced scores with that one change. The CSV retains every candidate.","","| Change | Four candidates in order |","|---|---|"]
        tests={"ra9":"Use RA9 pitching WAR","one_peak":"Use one peak season","low_work":"Lower peak and service workloads by 25%","high_work":"Raise peak and service workloads by 25%","without_october":"Remove the October component","without_best_season":"Remove best season from cumulative value","relief_whip":"Evaluate October relievers by WHIP","no_mvp":"Omit series MVP credit","half_mvp":"Halve MVP recognition","double_mvp":"Double MVP recognition","old_events":"Restore the pilot regular-game measure","no_field":"Omit the fielding component"}
        for opt,label in tests.items():
            subset=[r for r in stress if r["team"]==t and r["test"]==opt and int(r["rank"])<5]
            lookup={r["pid"]:r["name"] for r in rows}
            lines.append(f"| {label} | {', '.join(lookup[s['pid']] for s in sorted(subset,key=lambda r:int(r['rank'])))} |")
        lines+=["","## Separate August 30, 1981 comparison","","| Balanced reference | Four candidates in order |","|---|---|"]
        for label,group in (("Updated club comparisons",current),("1980 club comparisons",frozen)):
            lines.append(f"| {label} | {', '.join(r['name'] for r in group if r['team']==t and int(r['balanced_rank'])<5)} |")
        lines+=["","[Complete foundation board](foundation.csv) · [All candidate changes](candidate_changes.csv) · [Full sensitivity results](stress.csv) · [Methodology](../METHODOLOGY.md)",""]
        (directory/(file+".md")).write_text("\n".join(lines),encoding="utf8")
        for r in rows:
            pid=int(r["pid"])
            if pid not in OLD[t]|set(VOTES[t]) and int(r["balanced_rank"])>7:continue
            if pid in VOTES[t]:
                status="robust across four models" if int(r["top_four_models"])==4 else "closely contested" if t=="23" else "defensible editorial selection"
            else:status="excluded"
            ledger.append(dict(team=t,pid=pid,name=r["name"],pilot_selected=pid in OLD[t],proposed=pid in VOTES[t],
                   status=status,balanced_rank=r["balanced_rank"],models=r["top_four_models"],
                   stress_top_four=sum(s["team"]==t and s["pid"]==r["pid"] and int(s["rank"])<=4 for s in stress),
                   changed=(pid in OLD[t])!=(pid in VOTES[t])))
    assert sum(r["proposed"] for r in ledger)==12
    write_rows(directory/"decisions.csv",ledger)
if __name__=="__main__":run()

