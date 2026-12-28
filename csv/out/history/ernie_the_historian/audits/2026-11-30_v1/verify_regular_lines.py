"""Independent regular-season player-line and log spot checks. Read the calendars, not the league scoreboards."""
import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from datetime import date, datetime
from pathlib import Path
from zipfile import ZipFile

RAW = Path("csv/ootp_csv")
FIELDS = {"batting": ("ab", "r", "h", "rbi", "bb", "k"), "pitching": ("outs", "ha", "r", "er", "bb", "k", "hra")}
HEADERS = {"batting": "Player AB R H RBI BB K", "pitching": "Player IP H R ER BB K HR"}
ROW = re.compile(rb"<tr(?: [^>]*)?>(.*?)</tr>", re.S)
TABLE = re.compile(rb'<table [^>]*class="data sortable"[^>]*>(.*?)</table>', re.S)
PID = re.compile(rb'player_(\d+)\.html')
BOX = re.compile(rb'box_scores/game_box_(\d+)\.html')
DATE = re.compile(rb"<title>ABL Box Score, .*?, (\d\d/\d\d/\d{4})</title>")
TEAM = re.compile(rb'teams/team_(\d+)\.html"><img')


def read_raw(name):
    with (RAW / (name+".csv")).open(encoding="utf-8-sig",newline="",errors="replace") as stream:
        yield from csv.DictReader(stream, **({"escapechar":"\\"} if name=="messages" else {}))


def read_stats(data, teams, result):
    tables = TABLE.findall(data)
    if len(tables)!=4:
        raise ValueError("Incomplete box")
    for index,table in enumerate(tables):
        family = "batting" if index<2 else "pitching"
        head,*lines=ROW.findall(table)
        labels=re.findall(rb"<th [^>]+>([^<]+)</th>",head)
        n=len(FIELDS[family])
        if b" ".join(labels[:n+1]).decode()!=HEADERS[family]:
            raise ValueError(f"Unsupported columns {labels}")
        for line in lines:
            player=PID.search(line)
            if player:
                cells=re.findall(rb"<td [^>]+>(.*?)</td>",line,re.S)[1:n+1]
                if family=="pitching":
                    innings,partial=cells[0].split(b".")
                    if partial not in (b"0",b"1",b"2"):
                        raise ValueError("Unsupported fractional innings")
                    cells[0]=int(innings)*3+int(partial)
                totals=result[family][teams[index%2],int(player[1])]
                for i,value in enumerate(cells):
                    totals[i]+=int(value)


def main(out):
    clubs={int(r["team_id"]) for r in read_raw("teams") if r["league_id"]=="200" and r["level"]=="1" and r["allstar_team"]=="0"}
    official={f:defaultdict(Counter) for f in FIELDS}
    for f,fields in FIELDS.items():
        for r in read_raw("players_career_"+f+"_stats"):
            if r["league_id"]=="200" and r["level_id"]=="1" and r["split_id"]=="1" and r["game_id"]=="0" and 1972<=int(r["year"])<=1980:
                official[f][int(r["year"]),int(r["team_id"]),int(r["player_id"])].update({i:int(r[k]) for i,k in enumerate(fields)})
    notices={int(r["date"][:4]):date(*map(int,r["date"].split("-"))) for r in read_raw("messages")
             if r["league_id_0"]=="200" and "playoffs begin" in r["subject"].lower()}
    summaries=[]
    for y in range(1972,1981):
        print(f"Checking calendar-linked player lines for {y}",flush=True)
        decoded={f:defaultdict(Counter) for f in FIELDS}
        root=f"almanac_{y}"
        with ZipFile(Path("data_raw/ootp_html",root+".zip")) as z:
            links=set()
            for t in clubs:
                for month in range(1,13):
                    data=z.read(f"{root}/teams/team_{t}_schedule_{month}.html")
                    links.update(map(int,BOX.findall(data)))
            opening_box=z.read(f"{root}/box_scores/game_box_1.html")
            opener=datetime.strptime(DATE.search(opening_box)[1].decode(),"%m/%d/%Y").date()
            games=0
            for g in sorted(links):
                data=z.read(f"{root}/box_scores/game_box_{g}.html")
                dt=datetime.strptime(DATE.search(data)[1].decode(),"%m/%d/%Y").date()
                if opener<=dt<notices[y]:
                    teams=list(map(int,TEAM.findall(data.split(b"<!--RECAP",1)[0])))
                    if len(teams)!=2 or not set(teams)<=clubs:
                        raise ValueError(f"Bad game participants {y}/{g}")
                    read_stats(data,teams,decoded)
                    games+=1
            log=z.read(f"{root}/game_logs/log_1.html")
            samples=dict(game=1,bytes=len(log),player_links=len(PID.findall(log)),
                         has_first_inning=b"TOP OF THE 1ST" in log.upper(),
                         has_pitch_count=bool(re.search(rb"\b0-0:",log)))
        summary=dict(year=y,games=games,opening_log_sample=samples)
        for f,fields in FIELDS.items():
            source={(t,p):v for (yr,t,p),v in official[f].items() if yr==y}
            differences=[]
            for k in sorted(source.keys()|decoded[f].keys()):
                left,right=source.get(k,Counter()),decoded[f].get(k,Counter())
                diffs={field:left[i]-right[i] for i,field in enumerate(fields) if left[i]!=right[i]}
                if diffs or k not in source or k not in decoded[f]:
                    differences.append(dict(team=k[0],player=k[1],raw_minus_box=diffs,in_raw=k in source,in_boxes=k in decoded[f]))
            summary[f]=dict(fields=fields,raw_keys=len(source),box_keys=len(decoded[f]),differences=differences)
        summaries.append(summary)
    regular,post=set(),set()
    distinct_war=0
    for family in ("batting","pitching","fielding"):
        for r in read_raw("players_career_"+family+"_stats"):
            if r["league_id"]!="200" or r["level_id"]!="1" or int(r["year"]) not in range(1972,1981) or int(r["team_id"]) not in clubs:
                continue
            key=(int(r["year"]),int(r["team_id"]),int(r["player_id"]))
            if r["split_id"]==("0" if family=="fielding" else "1"):
                regular.add(key)
                if family=="pitching" and float(r["war"])!=float(r["ra9war"]):
                    distinct_war+=1
            elif r["split_id"]=="21":
                post.add(key)
    both=regular|post
    people={int(r["player_id"]):r for r in read_raw("players")}
    person_ids={p for y,t,p in both}
    club_pairs={(t,p) for y,t,p in both}
    eligibility=dict(regular_only_scope_people=len({p for y,t,p in regular}),both_scopes_people=len(person_ids),
                     both_scopes_franchise_player_pairs=len(club_pairs),unmatched_master=sorted(person_ids-people.keys()),
                     retired_at_capture=sum(people[p]["retired"]=="1" for p in person_ids if p in people),
                     postseason_only_people=sorted({p for y,t,p in post}-{p for y,t,p in regular}),
                     postseason_only_club_pairs=sorted(club_pairs-{(t,p) for y,t,p in regular}),
                     postseason_only_club_seasons=sorted(post-regular),
                     pitching_war_and_ra9war_differ=distinct_war)
    with out.open("x",encoding="utf-8") as stream:
        json.dump(dict(seasons=summaries,participation=eligibility),stream,indent=2)
        stream.write("\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("new_json_file",type=Path)
    args=parser.parse_args()
    if args.new_json_file.exists():
        parser.error("Use a new file to preserve prior results.")
    main(args.new_json_file)

