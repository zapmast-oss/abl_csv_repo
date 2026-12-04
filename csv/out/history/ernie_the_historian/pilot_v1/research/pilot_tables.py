"""Render the pilot-only evidence tables and record Ernie's editorial decisions."""
import argparse
import csv
import json
from pathlib import Path
from foundation import PILOT,WEIGHTS,write_rows

CLUBS={23:"Houston Mavericks",12:"Chicago Fire",22:"Philadelphia Fury"}
PICKS={23:[5828,2383,19,4532],12:[196,31,995,8025],22:[4940,6140,153,122]}
REASONS={23:"Alvarez earns the fourth place for six successive shortstop Golden Gloves and verified MVP awards in both final rounds of Houston's 1979 title run. Williamson is the balanced fourth pick.",
         12:"Four productive Morales seasons and five postseason home runs outweigh Yoo's shorter Chicago hitting peak.",
         22:"Schuckman's 202-hit season and Nierva's repeated combination of power and speed carry more franchise-specific weight here than the alternate fourth-place cases."}


def read(path):
    with path.open(encoding="utf8",newline="") as f:return list(csv.DictReader(f))


def show(rows,fields,headers):
    def value(v):
        if isinstance(v,float):return f"{v:.2f}"
        return str(v) if v!="" else "—"
    return "\n".join(["| "+" | ".join(headers)+" |","|"+"---|"*len(headers)]+["| "+" | ".join(value(r[f]) for f in fields)+" |" for r in rows])


def run(base):
    data=base/"data"; evidence=base/"evidence"; out=base/"boards";out.mkdir(exist_ok=True)
    raw=read(data/"foundation_1980_boards.csv");ext=read(data/"extension_1981-08-30_boards.csv");frozen=read(data/"extension_1981-08-30_frozen_boards.csv")
    variants=read(data/"foundation_stress_tests.csv")
    validation=json.loads((evidence/"pilot_validation.json").read_text(encoding="utf8"))
    decisions=[]
    for t in PILOT:
        subset=lambda rows:[r for r in rows if int(r["team"])==t]
        current=subset(raw);later=subset(ext);oldpeer=subset(frozen);stress=subset(variants)
        rows={int(r["pid"]):r for r in current}
        nextrows={int(r["pid"]):r for r in later}
        static={int(r["pid"]):r for r in oldpeer}
        for scope,records in (("through_1980",current),("through_1981-08-30",later)):
            chosen=set(PICKS[t])
            excluded=[int(r["pid"]) for r in records if int(r["pid"]) not in chosen][:2]
            for r in records:
                pid=int(r["pid"])
                if pid in chosen or pid in excluded:
                    decisions.append(dict(scope=scope,team=t,pid=pid,name=r["name"],editorial="selected" if pid in chosen else "strongest excluded",
                                          balanced_rank=r["balanced_rank"],models_selecting=r["top_four_models"],reason=REASONS[t]))
        ids={int(r["pid"]) for r in current[:12]}|set(PICKS[t])|{int(r["pid"]) for r in current if int(r["top_four_models"])}
        board=[]
        for r in current:
            if int(r["pid"]) in ids:
                board.append(dict(rank=r["balanced_rank"],name=r["name"],role=r["role"],C=float(r["cumulative"]),P=float(r["peak_greatness"]),L=float(r["longevity"]),
                                  I=float(r["impact"]),A=float(r["distinctions"]),score=float(r["balanced"]),votes=r["top_four_models"],
                                  call="Select" if int(r["pid"]) in PICKS[t] else ""))
        sb=[]
        for r in current:
            if int(r["pid"]) in ids:
                sb.append(dict(name=r["name"],**{m:r[m+"_rank"] for m in WEIGHTS},models=r["top_four_models"]))
        lines=[f"# {CLUBS[t]} decision board",f"Completed seasons 1972–1980. The complete candidate file contains {len(current)} club contributors. Each candidate retains the native player ID, category inputs, season values and output under all four models. The tables below show the leading group. [Complete foundation board](../data/foundation_1980_boards.csv)",
               "## Category scores",show(board,["rank","name","role","C","P","L","I","A","score","call"],["Rank","Player","Role","Value","Peak","Service","Impact","Honors/records","Balanced","Editorial"]),
               "## Four weighting models",show(sb,["name",*WEIGHTS,"models"],["Player","Balanced rank","Statistical greatness","Franchise legacy","Peak dominance","Top-four appearances"]),
               "## Strongest challenges",REASONS[t],"## Independent changes to the balanced method"]
        sets=[]
        for test in dict.fromkeys(r["test"] for r in stress):
            names=[r["name"] for r in sorted([q for q in stress if q["test"]==test],key=lambda q:int(q["rank"]))[:4]]
            sets.append(dict(test=test,first=", ".join(names)))
        lines.append(show(sets,["test","first"],["Test","First four, in score order"]))
        lines+=["## Dated extension","Through August 30, 1981. The two columns for 1981 use the same observed performance. One refreshes the comparison group and the other keeps the foundational club distributions. New candidates are included in both runs."]
        relevant=set(PICKS[t])|{int(r["pid"]) for r in current[:6]+later[:6]+oldpeer[:6]}
        rx=[]
        for r in later:
            pid=int(r["pid"])
            if pid in relevant:
                rx.append(dict(name=r["name"],old=rows.get(pid,{}).get("balanced_rank",""),new=r["balanced_rank"],fixed=static[pid]["balanced_rank"],oldscore=float(rows[pid]["balanced"]) if pid in rows else "",newscore=float(r["balanced"]),n=r["top_four_models"]))
        lines.append(show(rx,["name","old","new","fixed","oldscore","newscore","n"],["Player","1980 rank","1981 rank","1981 frozen peers","1980 score","1981 score","1981 model votes"]))
        teamyears=[r for r in validation["franchise_seasons"] if r["team"]==t and r["year"]<=1980]
        lines+=["## Year-by-year club record",show(teamyears,["year","w","l","place","rs","ra","playoffs","title"],["Season","W","L","Division place","Scored","Allowed","Qualified (1)","Champion (1)"]),
                "[Scoring contract](../METHODOLOGY.md) · [Full stress-test ranks](../data/foundation_stress_tests.csv) · [Extension board](../data/extension_1981-08-30_boards.csv) · [Frozen reference board](../data/extension_1981-08-30_frozen_boards.csv)"]
        (out/(CLUBS[t].split()[0].lower()+".md")).write_text("\n\n".join(lines)+"\n",encoding="utf8")
    write_rows(evidence/"editorial_decisions.csv",decisions)


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("base",type=Path);run(parser.parse_args().base)

