"""Replay Phase One coverage checks from the repository root into a new directory."""
import argparse
import csv
import hashlib
import itertools
import json
import re
import sqlite3
from collections import Counter, defaultdict
from datetime import date, datetime
from pathlib import Path
from zipfile import ZipFile

csv.field_size_limit(64_000_000)
RAW = Path("csv/ootp_csv")
HTML = Path("data_raw/ootp_html")
YEARS = range(1972, 1981)
FAMILIES = ("batting", "pitching", "fielding")
CONTROL_FIELDS = {
    "batting": ("ab", "h", "r", "hr", "bb", "pa", "d", "t", "k", "hp", "sf", "sb", "cs", "rbi"),
    "pitching": ("ha", "k", "r", "er", "w", "l", "s", "hra", "bb", "gs", "outs"),
    "fielding": ("po", "a", "e", "dp", "pb", "sba", "rto"),
}
POST_FIELDS = {"batting": ("ab", "r", "h", "rbi", "bb", "k"),
               "pitching": ("outs", "ha", "r", "er", "bb", "k", "hra")}
POST_SPLIT = "21"
TR = re.compile(rb"<tr\b[^>]*>(.*?)</tr>", re.S | re.I)
PLAYER = re.compile(rb"players/player_(\d+)\.html")
TEAM = re.compile(rb"teams/team_(\d+)\.html")
TITLE = re.compile(rb"<title>(.*?)</title>", re.S | re.I)
SOURCE_PATHS = set()


def rows(path):
    SOURCE_PATHS.add(path)
    with path.open(encoding="utf-8-sig", errors="replace", newline="") as stream:
        options = {"escapechar": "\\"} if path.name in {"messages.csv", "game_logs.csv"} else {}
        yield from csv.DictReader(stream, **options)


def raw(name):
    return rows(RAW / (name + ".csv"))


def iso(value):
    return date(*map(int, value.split("-"))).isoformat()


def historical(row):
    return row["league_id"] == "200" and int(row["year"]) in YEARS


def key(row):
    return int(row["year"]), int(row["team_id"])


def unique_index(records, make_key):
    index = {}
    for row in records:
        k = make_key(row)
        if k in index:
            raise ValueError(f"Duplicate dimension or control key {k}")
        index[k] = row
    return index


def write_csv(path, records):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def counter_delta(left, right, fields):
    return {f: left[f] - right[f] for f in fields if left[f] != right[f]}


def integer_stats(row, fields):
    return Counter({f: (3 * int(row["ip"]) + int(row["ipf"]) if f == "outs" and f not in row
                        else int(row[f])) for f in fields})


def active_teams():
    return unique_index((r for r in raw("teams") if r["league_id"] == "200"
                         and r["level"] == "1" and r["allstar_team"] == "0"), lambda r: int(r["team_id"]))


def player_checks(teams, hist, players, matrix, details):
    player_teams = defaultdict(set)
    post = {fam: defaultdict(Counter) for fam in POST_FIELDS}
    all_ids = defaultdict(set)
    for fam in FAMILIES:
        reg_split = "0" if fam == "fielding" else "1"
        control = "team_history_" + fam + ("_stats_stats" if fam == "fielding" else "_stats")
        controls = unique_index((r for r in raw(control) if historical(r) and r["level_id"] == "1"
                                 and r["split_id"] == ("1" if fam == "pitching" else "0")), key)
        aggs = defaultdict(Counter)
        season_teams = defaultdict(set)
        rowkeys, exact, split_counts, stint_counts = Counter(), Counter(), Counter(), Counter()
        advanced = defaultdict(list)
        outs_errors = outside = 0
        for row in raw("players_career_" + fam + "_stats"):
            if not historical(row) or row["level_id"] != "1":
                continue
            y, t = key(row)
            split, pid = row["split_id"], int(row["player_id"])
            split_counts[split] += 1
            if t not in teams or row.get("game_id", "0") != "0":
                outside += 1
                continue
            if split == POST_SPLIT and fam in post:
                post[fam][y, t, pid].update(integer_stats(row, POST_FIELDS[fam]))
                matrix[y, t]["post_" + fam + "_rows"] += 1
            if split != reg_split:
                continue
            player_teams[pid].add(t)
            all_ids[y, t].add(pid)
            season_teams[y, pid].add(t)
            stint = row.get("stint", "")
            rowkeys[y, t, pid, stint, row.get("position")] += 1
            exact[tuple(row.values())] += 1
            stint_counts[stint] += 1
            if fam == "pitching" and int(row["outs"]) != 3 * int(row["ip"]) + int(row["ipf"]):
                outs_errors += 1
            aggs[y, t].update(integer_stats(row, CONTROL_FIELDS[fam]))
            matrix[y, t][fam + "_rows"] += 1
            for f in ("war", "ra9war", "zr", "framing", "arm"):
                if f in row:
                    advanced[f].append(row[f])
        errors = []
        for k in matrix:
            if k not in controls or k not in aggs:
                raise ValueError(f"Missing {fam} control or lines at {k}")
            diff = counter_delta(aggs[k], integer_stats(controls[k], CONTROL_FIELDS[fam]), CONTROL_FIELDS[fam])
            if diff:
                errors.append([*k, diff])
            matrix[k][fam + "_control"] = "PASS" if not diff else "DIFF"
        details[fam] = dict(split_counts=split_counts, counted_stints=stint_counts,
                            duplicates_exact=sum(v-1 for v in exact.values()), duplicate_grain_excess=sum(v-1 for v in rowkeys.values()),
                            outside_franchise_or_game_zero=outside, multi_club_player_seasons=sum(len(v)>1 for v in season_teams.values()),
                            integer_outs_disagreements=outs_errors, control_fields=CONTROL_FIELDS[fam], control_differences=errors,
                            advanced={f:dict(blank=sum(not a for a in vals), zero=sum(float(a)==0 for a in vals if a),
                                             distinct=len(set(vals)), rows=len(vals)) for f, vals in advanced.items()})
    ids = set(player_teams)
    details["identity"] = dict(distinct_contributors=len(ids), missing_master=sorted(ids-players.keys()),
                               retired_in_capture=sum(players[i]["retired"]=="1" for i in ids if i in players),
                               current_team_outside_all_historical_clubs=sum(int(players[i]["team_id"]) not in v for i,v in player_teams.items() if i in players),
                               duplicate_display_names=sum(n>1 for n in Counter((players[i]["first_name"], players[i]["last_name"]) for i in ids if i in players).values()))
    for k, pids in all_ids.items():
        matrix[k]["distinct_contributors"] = len(pids)
        matrix[k]["retired_in_1981_capture"] = sum(players[i]["retired"]=="1" for i in pids if i in players)
    return post, all_ids


def current_checks(teams):
    league = next(r for r in raw("leagues") if r["league_id"] == "200")
    games = unique_index((r for r in raw("games") if r["league_id"] == "200"), lambda r: r["game_id"])
    regular = {i:r for i,r in games.items() if r["game_type"]=="0" and r["played"]=="1" and
               int(r["home_team"]) in teams and int(r["away_team"]) in teams and r["date"].startswith("1981-")}
    cutoff = max(iso(r["date"]) for r in regular.values())
    scores, innings, score_ids = Counter(), set(), set()
    duplicate_innings = 0
    for r in raw("games_score"):
        i = r["game_id"]
        if i in regular:
            k = (i, r["team"], r["inning"])
            duplicate_innings += k in innings
            innings.add(k)
            scores[i,r["team"]] += int(r["score"])
            score_ids.add(i)
    logs = {r["game_id"] for r in raw("game_logs") if r["game_id"] in regular}
    records = defaultdict(Counter)
    for r in regular.values():
        a, h = int(r["away_team"]), int(r["home_team"])
        away, home = int(r["runs0"]), int(r["runs1"])
        for t, rf, ra in ((a,away,home), (h,home,away)):
            records[t].update(g=1,w=int(rf>ra),l=int(rf<ra),r=rf)
    team_record = {int(r["team_id"]):r for r in raw("team_record") if int(r["team_id"]) in teams}
    current = []
    for t in sorted(teams):
        w = records[t]
        current.append(dict(team_id=t,team=teams[t]["abbr"],games=w["g"],wins=w["w"],losses=w["l"],
                            matches_team_record=all(w[f]==int(team_record[t][f]) for f in ("g","w","l"))))
    current_stats = {}
    for fam in ("batting","pitching"):
        fs = ("ab","h","r","hr") if fam=="batting" else ("outs","er","k","w","l")
        ag = defaultdict(Counter)
        for r in raw("players_career_"+fam+"_stats"):
            if r["year"]=="1981" and r["league_id"]=="200" and r["level_id"]=="1" and r["split_id"]=="1" and r["game_id"]=="0" and int(r["team_id"]) in teams:
                ag[int(r["team_id"])].update(integer_stats(r,fs))
        controls = {int(r["team_id"]):integer_stats(r,fs) for r in raw("team_"+fam+"_stats")
                    if r["year"]=="1981" and r["league_id"]=="200" and r["split_id"]==("1" if fam=="pitching" else "0")}
        current_stats[fam] = {t:counter_delta(ag[t],controls[t],fs) for t in teams if ag[t]!=controls[t]}
    game_ab = Counter()
    for r in raw("players_game_batting"):
        if r["game_id"] in regular and r["split_id"]=="0" and r["league_id"]=="200" and r["year"]=="1981":
            game_ab[int(r["team_id"])] += int(r["ab"])
    ab_check = {r["team_id"]: dict(game_ab=game_ab[int(r["team_id"])],team_ab=int(r["ab"]))
                for r in raw("team_batting_stats") if r["league_id"]=="200" and r["split_id"]=="0"
                and game_ab[int(r["team_id"])]!=int(r["ab"])}
    return dict(league_calendar=iso(league["current_date"]), latest_completed=cutoff, completed=len(regular),
                game_ab_vs_team_exceptions=ab_check,
                scheduled_remaining=sum(r["game_type"]=="0" and r["played"]=="0" for r in games.values()),
                observed_type_played=Counter(r["game_type"]+"/"+r["played"] for r in games.values()),
                missing_scores=sorted(set(regular)-score_ids), missing_logs=sorted(set(regular)-logs),
                duplicate_inning_side=duplicate_innings, score_disagreements=[i for i,r in regular.items()
                    if any(scores[i,str(s)]!=int(r["runs"+str(s)]) for s in (0,1))],
                standings_mismatches=sum(not r["matches_team_record"] for r in current), team_stat_differences=current_stats,
                captured_award_names={k:league[k] for k in ("pitcher_award_name","mvp_award_name","rookie_award_name","defense_award_name")}), current


def parse_post_box(data, y, tids, stats):
    tables = re.findall(rb'<table[^>]*class="data sortable"[^>]*>(.*?)</table>', data, re.S)
    if len(tables)!=4:
        raise ValueError(f"Unrecognized postseason box layout {TITLE.search(data)[1]!r}")
    for idx, table in enumerate(tables):
        fam = "batting" if idx<2 else "pitching"
        fields = POST_FIELDS[fam]
        expected = [b"AB",b"R",b"H",b"RBI",b"BB",b"K"] if idx<2 else [b"IP",b"H",b"R",b"ER",b"BB",b"K",b"HR"]
        header = re.findall(rb'<th[^>]*>(.*?)</th>', table.split(b"</tr>",1)[0], re.S)
        if header[1:1+len(fields)]!=expected:
            raise ValueError(f"Unrecognized box columns {header}")
        for row in TR.findall(table):
            player = PLAYER.search(row)
            if player:
                cells = re.findall(rb'<td class="dc">([^<]*)</td>', row)[:len(fields)]
                if fam=="pitching":
                    ip, frac = cells[0].split(b".")
                    if frac not in (b"0",b"1",b"2"):
                        raise ValueError(f"Invalid IP {cells[0]}")
                    cells[0] = 3*int(ip)+int(frac)
                if len(cells)!=len(fields):
                    raise ValueError("Incomplete player line")
                stats[fam][y,tids[idx%2],int(player[1])].update(dict(zip(fields,map(int,cells))))


def extract_box(data, y, game, day):
    title = TITLE.search(data)[1]
    date_in_title = datetime.strptime(title.rsplit(b", ",1)[1].decode(), "%m/%d/%Y").date().isoformat()
    if date_in_title!=day or f"GAME ID: {game} -".encode() not in data:
        raise ValueError(f"Scoreboard/box identity mismatch {y}/{game} on {day}: {title!r}")
    intro = data.split(b"<!--RECAP",1)[0]
    tids = [int(i) for i in re.findall(rb'teams/team_(\d+)\.html[^>]*><img',intro)]
    # The two rows end with the bold R, H and E columns in the native line score.
    lines = re.findall(rb'<td class="dc"><b>(\d+)</b></td>',intro)
    if len(tids)!=2 or len(lines)!=6:
        raise ValueError(f"Unexpected linescore {title!r}: {tids}, {lines}")
    return tids, [int(lines[0]), int(lines[3])]


def archive_awards(z, root, y, awards):
    out = []
    for conference in ("0","1"):
        for page, codes in (("sl_award_winners",["5","4","6","13"]),
                            ("sl_golden_glove_award_winners",["7"]*9),
                            ("sl_silver_slugger_award_winners",["11"]*9)):
            member = f"{root}/history/{page}_200_{conference}.html"
            content = z.read(member)
            selected = [r for r in TR.findall(content) if f"sl_stats_200_{conference}_{y}.html".encode() in r and PLAYER.search(r)]
            if len(selected)!=1:
                raise ValueError(f"Ambiguous award row {member}, {y}")
            pids = [int(i) for i in PLAYER.findall(selected[0])]
            if len(pids)!=len(codes):
                raise ValueError(f"Unexpected number of positions {member}, {y}: {pids}")
            for pos,(pid,code) in enumerate(zip(pids,codes),1):
                matches = [r for r in awards[y,conference,code] if int(r["player_id"])==pid]
                team_links = TEAM.findall(selected[0]) if page=="sl_award_winners" else []
                expected_pos = pos if code=="7" else pos+1 if code=="11" else 0
                out.append(dict(year=y,subleague=conference,award_id=code,html_slot=pos,player_id=pid,
                                first_place_rows=len(matches),reported_team=matches[0]["team_id"] if len(matches)==1 else "",
                                archive_team=int(team_links[pos-1]) if team_links else "",
                                archive_position=expected_pos,raw_position=matches[0]["position"] if len(matches)==1 else "",
                                source_member=member))
    return out


def annual_archive(y, teams, matrix, pids, start, post_stats, awards):
    archive = HTML/f"almanac_{y}.zip"
    SOURCE_PATHS.add(archive)
    root = f"almanac_{y}"
    with ZipFile(archive) as z:
        members = set(z.namelist())
        sizes = sum(i.file_size for i in z.infolist())
        pattern = re.compile(rf"{root}/leagues/league_200_scores_({y}_\d\d_\d\d)\.html$")
        boards = sorted((m[1].replace("_","-"), n) for n in members if (m:=pattern.fullmatch(n)))
        by_day = defaultdict(list)
        board_ids = set()
        for day, member in boards:
            for gid in re.findall(rb'box_scores/game_box_(\d+)\.html', z.read(member)):
                by_day[day].append(int(gid))
                board_ids.add(int(gid))
        calendar_links = defaultdict(set)
        for t, month in itertools.product(teams, range(1,13)):
            page = z.read(f"{root}/teams/team_{t}_schedule_{month}.html")
            for gid in re.findall(rb'box_scores/game_box_(\d+)\.html', page):
                calendar_links[int(gid)].add(t)
        recovered = []
        for gid in sorted(calendar_links.keys()-board_ids):
            data = z.read(f"{root}/box_scores/game_box_{gid}.html")
            box_date = TITLE.search(data)[1].rsplit(b", ",1)[1].decode()
            day = datetime.strptime(box_date,"%m/%d/%Y").date().isoformat()
            clubs, score = extract_box(data,y,gid,day)
            if calendar_links[gid]!=set(clubs) or not day.startswith(str(y)):
                raise ValueError(f"Unconfirmed calendar supplement {y}/{gid}")
            by_day[day].append(gid)
            recovered.append(dict(game=gid,day=day,teams=clubs,runs=score))
        first = TITLE.search(z.read(f"{root}/box_scores/game_box_1.html"))[1].rsplit(b", ",1)[1].decode()
        opener = datetime.strptime(first,"%m/%d/%Y").date().isoformat()
        schedule = z.read(f"{root}/leagues/league_200_schedule_evaluation.html")
        ev = {}
        for row in TR.findall(schedule):
            tid = TEAM.search(row)
            if tid and int(tid[1]) in teams:
                cells = [int(n) for n in re.findall(rb"<td[^>]*>(\d+)</td>",row)]
                ev[int(tid[1])] = cells[3::3]
        if ev.keys()!=teams.keys():
            raise ValueError(f"Incomplete schedule evaluation {y}")
        archive_pids = {int(n.rsplit("_",1)[1][:-5]) for n in members if re.fullmatch(rf"{root}/players/player_\d+\.html",n)}
        message_day, mid, dcs = start
        totals, games, counts = defaultdict(Counter), {}, Counter()
        playoff_pairs = defaultdict(Counter)
        last_pair = None
        tiebreaks = []
        special_teams = Counter()
        for day, ids in sorted(by_day.items()):
            for gid in ids:
                if gid in games:
                    raise ValueError(f"Repeated board game {gid}/{y}")
                box = f"{root}/box_scores/game_box_{gid}.html"
                if box not in members:
                    raise ValueError(f"Missing linked box {box}")
                data = z.read(box)
                tids,runs = extract_box(data,y,gid,day)
                has_log = f"{root}/game_logs/log_{gid}.html" in members
                if not all(t in teams for t in tids):
                    if any(t in teams for t in tids):
                        raise ValueError(f"Unclassified mixed game {box}")
                    kind = "special"
                elif day<opener:
                    kind = "spring"
                elif day<message_day:
                    kind = "regular"
                else:
                    kind = "post"
                games[gid] = (day,kind)
                counts[kind] += 1
                counts["missing_log"] += not has_log
                if kind=="special":
                    special_teams["/".join(map(str,tids))]+=1
                    continue
                if calendar_links[gid]!=set(tids):
                    raise ValueError(f"Calendar/box club disagreement {y}/{gid}")
                for i,t in enumerate(tids):
                    c = totals[t]
                    c[kind] += 1
                    c[kind+"_logs"] += has_log
                    if kind=="regular":
                        c["wins"] += runs[i]>runs[1-i]
                        c["losses"] += runs[i]<runs[1-i]
                        c["runs"] += runs[i]
                        c["allowed"] += runs[1-i]
                        if c[kind]>162 and i==0:
                            tiebreaks.append(dict(game=gid,date=day,away=tids[0],home=tids[1],away_runs=runs[0],home_runs=runs[1]))
                if kind=="post":
                    if runs[0]==runs[1]:
                        raise ValueError("Undecided postseason result")
                    pair = tuple(sorted(tids))
                    last_pair = pair
                    playoff_pairs[pair][tids[int(runs[1]>runs[0])]] += 1
                    parse_post_box(data,y,tids,post_stats)
        for t in teams:
            cell, c = matrix[y,t], totals[t]
            cell.update(spring_games=c["spring"], regular_boxes=c["regular"], regular_logs=c["regular_logs"],
                        archive_regular_wins=c["wins"], archive_regular_losses=c["losses"],
                        post_boxes=c["post"], post_logs=c["post_logs"],
                        archive_regular_runs=c["runs"],archive_regular_runs_allowed=c["allowed"],
                        archive_schedule_control="PASS" if ev[t][:5]==[c["spring"],0,c["regular"],0,c["post"]] else "DIFF",
                        contributor_page_ids_missing=len(pids[y,t]-archive_pids))
            if cell["made_playoffs"] != int(c["post"]>0):
                raise ValueError(f"Playoff qualification disagreement {y}/{t}")
        gs_win = max(last_pair,key=lambda t:playoff_pairs[last_pair][t])
        archive_q = {t for t,v in totals.items() if v["post"]}
        award_rows = archive_awards(z,root,y,awards)
        split_titles = {}
        for f in ("batting","pitching"):
            for s in (1,2,3,21):
                member = f"{root}/teams/team_1_{f}_stats_0_{s}.html"
                split_titles[f+str(s)] = TITLE.search(z.read(member))[1].decode()
        for r in recovered:
            r["category"]=games[r["game"]][1]
        seeding = []
        for conf in (0,1):
            clubs = {t:matrix[y,t] for t in teams if matrix[y,t]["subleague"]==conf}
            champs = [t for t,c in clubs.items() if c["place"]==1]
            wild, = [t for t,c in clubs.items() if c["place"]!=1 and c["made_playoffs"]]
            pct = lambda t: clubs[t]["wins"]/clubs[t]["games"]
            top = [t for t in champs if pct(t)==max(map(pct,champs))]
            opponent, = [t for pair in dcs if wild in pair for t in pair if t!=wild]
            seeding.append(dict(subleague=conf,division_winners=champs,top_record_ids=top,wild_card=wild,
                                wild_card_opponent=opponent,top_record_match=opponent in top,
                                best_remaining_pct=pct(wild)==max(pct(t) for t in clubs if t not in champs)))
        return dict(year=y, regular_starts=opener, regular_ends=max(day for day,kind in games.values() if kind=="regular"),
                    postseason_ends=max(day for day,kind in games.values() if kind=="post"),
                    calendar_supplements=recovered,special_club_ids=special_teams,
                    seeding=seeding,dcs_pairs_found_in_boxes=all(tuple(sorted(p)) in playoff_pairs for p in dcs),
                    playoff_notice=message_day, playoff_message_id=mid,
                    dcs_pairings=dcs, dcs_qualifiers_match={t for pair in dcs for t in pair}==archive_q,
                    boxes_by_category=counts, daily_scoreboards=len(boards), paired_series=len(playoff_pairs),
                    all_series_have_four_win_winner=all(max(v.values())==4 for v in playoff_pairs.values()),
                    grand_series_pair=last_pair, grand_series_winner=gs_win, grand_series_wins=dict(playoff_pairs[last_pair]),
                    champion_flag_matches=matrix[y,gs_win]["champion"]==1 and sum(matrix[y,t]["champion"] for t in teams)==1,
                    extra_regular_games=tiebreaks, schedule_control_errors=[t for t in teams if matrix[y,t]["archive_schedule_control"]!="PASS"],
                    archive_compressed_bytes=archive.stat().st_size, archive_member_bytes=sizes, archive_player_pages=len(archive_pids),
                    archive_box_pages_all_leagues=sum("/box_scores/game_box_" in n for n in members),
                    archive_log_pages_all_leagues=sum("/game_logs/log_" in n for n in members),
                    split_titles=split_titles), award_rows


def prior_outputs(y, matrix):
    folder = Path("csv/out/almanac")/str(y)
    def table(n):
        return rows(folder/f"{n}_{y}_league200.csv")
    g = list(table("games"))
    roster_stats = {}
    for fam in ("batting","pitching"):
        lines = list(table("player_"+fam))
        beyond = 0
        for r in lines:
            years = re.findall(r"\b(?:19|20)\d\d\b",r["From-To"])
            beyond += bool(years and max(map(int,years))>y)
        data = "\n".join("|".join(str(r.get(f,"")) for f in ("player_name","From-To","G","AB","H","W","IP")) for r in lines)
        roster_stats[fam] = dict(rows=len(lines), missing_team=sum(not r["team_id"] for r in lines),
                                 explicit_span_beyond_season=beyond, content_signature=hashlib.sha256(data.encode()).hexdigest())
    standing = list(table("league_season_summary"))
    st_diff = []
    for r in standing:
        c = matrix[y,int(r["team_id"])]
        if [int(r[f]) for f in ("wins","losses","runs_for","runs_against")] != [c[f] for f in ("wins","losses","archive_regular_runs","archive_regular_runs_allowed")]:
            st_diff.append(int(r["team_id"]))
    half = list(table("half_summary"))
    half_games = Counter()
    for r in half:
        half_games[int(r["team_id"])]+=int(r["half_games"])
    qualified = {int(r["team_id"]) for r in table("league_champions")}
    raw_q = {t for (season,t),v in matrix.items() if season==y and v["made_playoffs"]}
    return dict(generated_game_rows=len(g),first_date=min(r["game_date"] for r in g),last_date=max(r["game_date"] for r in g),
                synthetic_game_keys=len({r["game_id"] for r in g}), player_extracts=roster_stats,
                standing_rows=len(standing),season_summary_diff=st_diff, qualifier_file_difference=sorted(qualified^raw_q),
                half_totals_mismatch_teams=sum(half_games[t]!=c["games"] for (season,t),c in matrix.items() if season==y))


def inventory():
    result = []
    shelves = {
        "csv/ootp_csv":"raw CSV, top-level files", "data_raw/ootp_html":"OOTP HTML and annual archives",
        "csv/in/almanac_core":"selected league report copies", "csv/out/almanac":"derived annual tables and reports",
        "csv/out/eb":"EB research and selected native Grand Series pages", "csv/abl_statistics":"sortable captures",
        "csv/statsplus":"supplemental model and report captures", "csv/out/star_schema":"derived tables",
        "csv/out/story":"editorial and evidence products", "csv/out/control":"source registry, manifests and preflights",
        "csv/out/statsplus_repair":"1978 postseason repair", "data_work":"working SQLite",
        "csv/abl_scripts":"existing analysis and ETL", "docs":"governance and operational references",
        "_chatgpt_project_source":"dated research and voice guide", "csv/docs":"almanac and EB guidance",
        "csv/csv":"secondary nested docs and outputs", "csv/out/archive":"older generated captures",
        "output/newsroom":"newsroom research and production", "output/eab":"website editions",
    }
    for loc, role in shelves.items():
        folder=Path(loc)
        paths=folder.glob("*") if loc=="csv/ootp_csv" else folder.rglob("*")
        sizes=[p.stat().st_size for p in paths if p.is_file()]
        result.append(dict(path=loc, role=role,files=len(sizes), bytes=sum(sizes)))
    return result


def run(out):
    teams = active_teams()
    hist = unique_index((r for r in raw("team_history") if historical(r)), key)
    records = unique_index((r for r in raw("team_history_record") if historical(r)), key)
    people = unique_index(raw("players"),lambda r:int(r["player_id"]))
    matrix = {}
    for y,t in itertools.product(YEARS,sorted(teams)):
        h, r = hist[y,t], records[y,t]
        matrix[y,t] = dict(year=y,team_id=t,franchise=h["name"].strip()+" "+h["nickname"].strip(),abbr=h["abbr"].strip(),
                           subleague=int(h["sub_league_id"]),division=int(h["division_id"]),
                           games=int(r["g"]),wins=int(r["w"]),losses=int(r["l"]),place=int(r["pos"]),
                           made_playoffs=int(h["made_playoffs"]),champion=int(h["won_playoffs"]),
                           batting_rows=0,pitching_rows=0,fielding_rows=0,post_batting_rows=0,post_pitching_rows=0)
    details = {"league_id":200,"foundation":[1972,1980]}
    details["franchise_ids"] = sorted(teams)
    details["snapshot_identity_changes"] = [[y,t] for (y,t),r in hist.items() if any(
        r[k].strip()!=teams[t][k].strip() for k in ("name","nickname","abbr","sub_league_id","division_id"))]
    post,pids = player_checks(teams,hist,people,matrix,details)
    details["current_1981"],current = current_checks(teams)
    notices = {}
    for r in raw("messages"):
        if r["league_id_0"]=="200" and "playoffs begin" in r["subject"].lower() and int(r["date"][:4]) in YEARS:
            participants = list(map(int,re.findall(r":team#(\d+)>",r["body"])))
            if len(participants)!=8:
                raise ValueError(f"Unexpected opening notice {r['message_id']}")
            notices[int(r["date"][:4])] = iso(r["date"]), int(r["message_id"]), list(zip(participants[::2],participants[1::2]))
    award_groups = defaultdict(list)
    award_counts = Counter()
    unmapped_teams = Counter()
    for r in raw("players_awards"):
        if historical(r):
            award_counts[r["award_id"],r["finish"]] += 1
            if r["finish"]=="1":
                award_groups[int(r["year"]),r["sub_league_id"],r["award_id"]].append(r)
                if int(r["team_id"]) not in teams:
                    unmapped_teams[r["award_id"]]+=1
    details["award_code_finish_counts"] = {"/".join(k):v for k,v in sorted(award_counts.items())}
    details["winning_award_rows_without_franchise_by_code"] = unmapped_teams
    box_stats = {f:defaultdict(Counter) for f in POST_FIELDS}
    years,award_rows=[],[]
    for y in YEARS:
        print(f"Checking {y}",flush=True)
        report,checked_awards=annual_archive(y, teams, matrix, pids, notices[y], box_stats, award_groups)
        report["derivatives"]=prior_outputs(y,matrix)
        years.append(report)
        award_rows.extend(checked_awards)
    details["postseason_player_checks"]={}
    for f,fields in POST_FIELDS.items():
        diffs=[]
        for k in sorted(post[f].keys() | box_stats[f].keys()):
            a,b=post[f].get(k),box_stats[f].get(k)
            delta=counter_delta(a or Counter(),b or Counter(),fields)
            if delta or a is None or b is None:
                diffs.append(dict(year=k[0],team=k[1],player=k[2],in_raw=a is not None,in_box=b is not None,raw_minus_box=delta))
        details["postseason_player_checks"][f]=dict(fields=fields, raw_player_team_years=len(post[f]),
            box_player_team_years=len(box_stats[f]),exceptions=diffs)
    for a in award_rows:
        t = int(a["reported_team"]) if a["reported_team"] else None
        a["winner_has_same_club_regular_line"]=a["player_id"] in pids.get((a["year"],t),set())
    league_hist=[r for r in raw("league_history") if historical(r)]
    details["conference_history_rows"]=len(league_hist)
    details["regular_season_award_history_mismatches"]=[]
    for r in league_hist:
        codes=[("5","best_hitter_id"),("4","best_pitcher_id"),("6","best_rookie_id")]
        codes.extend(("7",f"best_fielder_id{pos}") for pos in range(1,10))
        for code,field in codes:
            winners=award_groups[int(r["year"]),r["sub_league_id"],code]
            if not any(w["player_id"]==r[field] for w in winners):
                details["regular_season_award_history_mismatches"].append([r["year"],r["sub_league_id"],field])
    stars=Counter((r["year"],r["sub_league_id"],r["all_star"]) for r in raw("league_history_all_star") if historical(r))
    award_stars=Counter((r["year"],r["sub_league_id"],r["player_id"]) for (y,s,code),group in award_groups.items() if code=="9" for r in group)
    details["all_star_check"]=dict(history_rows=stars.total(),award9_first_rows=award_stars.total(),
                                   only_history=sum((stars-award_stars).values()),only_awards=sum((award_stars-stars).values()))
    batting=unique_index((r for r in raw("team_history_batting_stats") if historical(r)),key)
    pitching=unique_index((r for r in raw("team_history_pitching_stats") if historical(r)),key)
    for k,c in matrix.items():
        c["archive_record_control"]="PASS" if all(c[f]==c["archive_regular_"+f] for f in ("wins","losses")) and c["games"]==c["regular_boxes"] else "DIFF"
        c["archive_run_control"]="PASS" if c["archive_regular_runs"]==int(batting[k]["r"]) and c["archive_regular_runs_allowed"]==int(pitching[k]["r"]) else "DIFF"
    details["trade_rows_by_year"]=dict(sorted(Counter(r["date"][:4] for r in raw("trade_history") if int(r["date"][:4]) in YEARS
        and int(r["team_id_0"]) in teams and int(r["team_id_1"]) in teams).items()))
    details["per_game_export_year_counts"]={n:dict(Counter(r["year"] for r in raw(n) if r["league_id"]=="200")) for n in ("players_game_batting","players_game_pitching_stats")}
    db=Path("data_work/abl.db")
    SOURCE_PATHS.add(db)
    with sqlite3.connect(db.resolve().as_uri()+"?mode=ro&immutable=1",uri=True) as con:
        details["sqlite_tables"]={n:con.execute('select count(*) from "'+n+'"').fetchone()[0] for n, in con.execute("select name from sqlite_master where type='table'")}
        details["sqlite_manager_seasons"]=con.execute("select min(season),max(season) from fact_manager_season").fetchone()
    details["seasons"]=years
    ledger=inventory()
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=False)
    write_csv(out/"franchise_season_coverage.csv",list(matrix.values()))
    write_csv(out/"current_1981_team_checks.csv",current)
    write_csv(out/"award_crosschecks.csv",award_rows)
    write_csv(out/"source_inventory.csv",ledger)
    (out/"validation.json").write_text(json.dumps(details,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    reference_globs=["csv/ootp_csv/*.csv","docs/ABL*.md","_chatgpt_project_source/*.md",
                     "csv/docs/abl*.md","README.md","VALIDATION_RUNBOOK.md","csv/out/control/abl_source_registry.*",
                     "csv/abl_scripts/z_abl_almanac_*.py","csv/abl_scripts/z_chicago_fire_deep_history*.py",
                     "csv/abl_scripts/z_abl_current_state_preflight_validate.py","csv/abl_scripts/z_abl_grand_series*.py",
                     "csv/out/statsplus_repair/*validation.md","csv/out/story/investigations/chicago_fire_deep_history*.md",
                     "data_raw/ootp_html/leagues/league_200_home.html","csv/out/eb/eb_regular_season_pack*md",
                     "csv/out/docs/abl_data_catalog.csv","csv/out/almanac/1972/series_summary_clean_*",
                     "csv/out/almanac/1972/transactions_1972_league200.csv","data_raw/ootp_html/almanac_1972_league200_only.zip",
                     "csv/abl_scripts/z_abl_validate_eb_pack_any.py","csv/abl_scripts/z_abl_all_star_break_1981_player_pack_from_raw.py"]
    sources=SOURCE_PATHS.union(*(set(Path(".").glob(p)) for p in reference_globs))
    write_csv(out/"input_fingerprints.csv",[dict(path=p.as_posix(),bytes=p.stat().st_size,sha256=digest(p)) for p in sorted(sources)])
    print(f"Saved {len(matrix)} coverage rows to {out}")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("new_directory",type=Path)
    args=parser.parse_args()
    if args.new_directory.exists():
        parser.error("Use a new output directory to preserve prior audit results.")
    run(args.new_directory)


