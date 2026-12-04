# Pilot methods and amendments to Phase One

**Edition 1. Pilot scope approved for Houston (23), Chicago (12) and Philadelphia (22).** The original audit, methodology, code and fingerprints remain in their versioned directory. This document records the decisions used for this pilot. All calculations use league 200. The foundation ends with completed play on November 1, 1980 and includes subsequently dated honors explicitly awarded for 1980. The extension ends with games of August 30, 1981. Its partial season receives only service and awards already observed.

## Population, controls and available research

The primary analytical artifact is a  SQLite database. Its `game` key is (year, native game ID). Annual league-200 scoreboards and monthly club calendars supply the union of games. Both club calendars must agree with the native box participants for a franchise game. The native box date, season opener, raw playoff notice, historical schedule counts, run totals and records establish the competition. Nine regular-season and two postseason boxes carry `scoreboard=0`. Keep all eleven in official results. Separate rows retain spring, All-Star and Future Stars games. Current exports use played type 0 for the regular season and the audited inning-score and log controls. [Canonical game population and recovered IDs](evidence/pilot_validation.json)

| Warehouse relation | Grain and source |
|---|---|
| `game`, `event` | One game per year/ID and one verified threshold event per game, team, player and event type. Archive sources give the exact box member. Replace the directory and name prefix to find the paired log. The 1981 rows reference the raw game export and join by game ID. |
| `team`, `league_season` | Team-season with identity, conference, division, record, runs, finish, qualification and title. Conference-year sums are available in the view. Sum both conferences for league totals. Current postseason qualification and championship fields remain null. |
| `batting`, `pitching`, `fielding` | Player–team–season–competition–stint, with a position on fielding rows. `source_row` is the 1-based CSV data-row number in the corresponding `players_career_*_stats.csv`. The tested raw filters and all period stints are retained. Position innings use integer outs. |
| `person`, `participation` | Stable IDs/names and snapshot retirement flag. The participation view unions all three stat families across competitions. It includes team 23/player 7142 in October 1980. Current club and retired status have no bearing on past franchise attribution. |
| `foundation_franchise_*`, `foundation_league_*`, `through_1981_08_30_*` | Separate batting and pitching career views summed from source stints. Every output retains the competition column. Offensive and pitching records, league and franchise careers, and milestone crossings can be queried independently. |
| `award`, `movement` | Dated awards with code, finish, position, player, conference and club. Dated native trade descriptions retain both teams and player-ID tokens. Both tables retain source row numbers. Releases, promotions and assignments require a player-page or transaction search. |
| `checkpoint`, `diagnostic` | Version signature and elapsed time for each completed transaction, and source discrepancies. The edition manifest fingerprints scripts, data, technical evidence and journalism. |

Duplicate-grain indexes and source-to-view checks guard against adding left/right splits, team totals or duplicate stints. Regular/postseason batting and pitching use split 1/21 and game 0, fielding uses split 0. Our independent aggregation checked every historical franchise–player–competition key against raw counting lines. The inherited independent box checks cover six batting and seven pitching fields for every regular and postseason player line. Present team assignments play no part in these joins. [Reproducible queries](research/research_queries.sql) · [Validation evidence](evidence/pilot_validation.json) · [Phase One audit](../audits/2026-11-30_v1/AUDIT.md)

## Scoring contract

All 533 foundational pilot club–player pairs stay on the boards. The percentile of value *x* is 100 × (number below *x* + half the number tied) / pool size. An all-equal pool maps to 50 at that value. Sort by unrounded model score, then raw primary club value, then stable player ID for a deterministic display order. The four weights use the same five category inputs.

| Model | Cumulative | Peak | Sustained service | Impact | Awards and records |
|---|---:|---:|---:|---:|---:|
| Balanced editorial starting point | 35 | 25 | 15 | 15 | 10 |
| Statistical greatness | 45 | 35 | 10 | 5 | 5 |
| Franchise legacy | 25 | 20 | 25 | 20 | 10 |
| Peak dominance | 25 | 45 | 10 | 10 | 10 |

**Cumulative value.** Sum the native regular-season value of the player’s primary job in each club-season. A batting season uses batting WAR. A pitching season uses pitching WAR. We compare PA/300 with pitching outs divided by the starter or reliever workload, choosing the larger share, with batting winning a tie. This conservative amendment avoids adding WAR implementations whose overlapping components could not be established. It can undercredit a meaningful second job. Each board records the value used in each season. Pitching RA9-WAR supplies a full alternative pitching-value test. The two pitching measures differ on 4,135 of 4,146 foundational regular lines. Their exact internal replacement and park adjustments remain unverified. StatsPlus WAR and sortable-report WAR supply no selection points.

**Peak greatness.** For each season and role, rank native WAR per 600 PA or 600 outs against every active ABL franchise stint with positive exposure in that peer group. Position comes from most defensive outs for that club-season. Use DH when batting has no field position. Pitchers with at least half their appearances as starts are starters. Other pitchers are relievers. Shrink percentiles toward 50 with the factor exposure/(exposure + reference). The references are 300 PA, 300 starter outs and 120 relief outs. Average up to the best three adjusted season percentiles. One observed peak can stand on its own. The one-peak and workload variants show how much this choice matters.

**Sustained service.** Count club-seasons reaching the material workload and a raw role performance percentile strictly above 50. Normalize that count against the complete franchise population. Small stints remain eligible for the board and cumulative measure. Defense-only workload is reviewed separately where the performance denominator is absent. Four foundational Houston participants lack a scorable primary peak. Their lower and upper bounds all fall below the balanced selection cut. Chicago and Philadelphia have no missing peak in the foundational board.

**Postseason and historical impact.** Half the category is individual October performance. Use OPS for hitters and inverted ERA for pitchers, ranking pooled franchise careers within the discipline across the league. Where both disciplines appear, compare postseason PA/20 to outs/15 for the primary one. Shrink by 20 PA or 15 outs. Represent “club had no postseason,” “club qualified but no scored appearance” and “observed” separately. Both no-opportunity situations receive neutral 50. Undefined October rates get the neutral estimate and the underlying workload remains visible. Philadelphia’s zero qualifying years give every candidate the same October term.

The other half uses an exhaustive, bounded search of regular-season boxes for five-hit games or games with at least 12 pitching strikeouts. Count qualifying player-games per franchise and compare to its entire eligible population. In 1981 the same tests use player-game lines filtered to completed regular-season IDs. This is the pilot’s reproducible substitute for an open-ended milestone bonus. It favors hitters with high hit totals and strikeout starters, and supplies little evidence for many relievers or fielders. Removing the October half and assigning its share to regular events is a deliberately severe test of this imbalance. Leverage, clinching plays and series MVPs remain available for cited editorial judgment.

**Awards, records and distinctions.** Count three points for a verified conference MVP or top pitcher, two for top rookie or reliever, one per Golden Glove, Toby Harrah positional honor or All-Star selection. Credit two points for each of five franchise single-season record domains a player holds or shares at the cutoff: HR, hits, steals, pitching strikeouts and saves. A player earns a record type once even with multiple tied seasons. Compare the resulting point total within the franchise. Keep records in this category and exceptional game thresholds in impact. Peak and cumulative value share underlying performance. The best-season-removal stress test measures that overlap. Period awards, championship membership and series MVP awards receive no automatic points.

**Missing data and defense.** Keep a missing peak blank. Show the weighted 0–100 bounds, available-weight score and neutral midpoint used for display in each model’s columns. A zero service count means the threshold was not attained. A missing defensive position or rate provides no defensive assessment. Fielding outs, role-specific zone values and Golden Gloves are available for review. We credit the award once and compare native zone rating only within a position and stated workload. We use no run-to-win conversion or additive defense bonus. Player PO, A, E and passed balls agree with historical team controls. The all-position DP, steal and throwout sums have different semantics. Framing and arm zeros do not establish defensive failure. Alvarez’s verified shortstop record and two dated series honors materially affect the close Houston editorial choice.

**1981 and sensitivity.** Append 1981 participation only in separately named outputs. The refreshed board recomputes franchise distributions and October peers. The frozen board uses the foundational franchise and October reference distributions, with 1981 performance compared to contemporaneous 1981 role peers. Both boards admit new players. Available distinctions can change when a franchise record changes hands. The one-to-four model vote count measures agreement about inclusion, separate from ordinal rank. Additional balanced tests replace pitching WAR with RA9-WAR, use a single peak, move workload references ±25%, replace the October half with regular events, remove the highest-value season from cumulative value, and use inverted WHIP for career relievers in October. Each test changes one convention. [All ranks and inputs](data/foundation_1980_boards.csv) · [Stress tests](data/foundation_stress_tests.csv)

## Award and current-batch investigations

The annual conference award slots and All-Star recipients retain Phase One’s checks. For the additional classifications we compared the raw award date, finish and player with the same player’s dated native history entry in that year’s ZIP. Individual gaps remain visible, even when the code itself is identifiable.

| Code / finish | Local meaning | Matched dated entries / rows |
|---|---|---:|
| 0 / 1 | Player of the Week | 448 / 450 |
| 1 / 1 | Pitcher of the Month | 108 / 108 |
| 2 / 1 | Batter of the Month | 108 / 108 |
| 3 / 1 | Rookie of the Month | 108 / 108 |
| 9 / 2 | All-Star Futures Game selection | 467 / 468 |
| 14 / 1 | Member of the Grand Series championship club | 395 / 401 |
| 15 / 1 | MVP of a postseason series | 62 / 63 |

The finish field is code-dependent. In code 9, finish 2 denotes a different game from the major-league All-Star selection. For code 15 use the native dated wording to identify the round. Ten individual rows lack the matching dated entry in this test. The machine ledger preserves them. Future selections, team membership, non-winning award finishes and unconfirmed row classifications get no definitive scoring credit. [Individual award-code checks](evidence/award_code_checks.csv)

In the 1981 capture St. Louis player lines have 5,046 PA and 4,352 AB. Its team summary says 5,044 and 4,350. Houston’s player lines have 5,106 PA, 4,477 AB and 793 strikeouts, against 5,104, 4,475 and 792 in the team summary. The completed player-game batting AB match the opposing player-game pitchers’ AB faced on **all 3,142 team sides**. Phase One independently reconciled all 1,571 finals and club records. The exact bookkeeping cause remains open. Use individual source counts for the pilot and label affected team-derived rates provisional. The validation file separately tests charging each eligible Houston hitter two fewer 1981 PA, one player at a time. These are sensitivity scenarios. Canonical rows retain their original values. [Diagnostic and scenario results](evidence/pilot_validation.json)

## Replay and continuation

From the repository root, the following command builds a fresh edition of the analytical artifacts and decision tables. Python’s standard library is sufficient.

```powershell
python -B -X utf8 csv/out/history/ernie_the_historian/pilot_v1/research/replay.py tmp/ernie-pilot-new-replay
```

A matching rerun checks file hashes and skips completed stages. The warehouse commits core input rows, each archive year and the 1981 extension in distinct SQLite transactions. Changed source or method signatures require a new edition. Reuse the completed Phase One files under their original paths. To inspect a statistic, begin with the board’s player/club IDs and year list, select the relevant warehouse lines, then follow the source row or native game link. Finish an event claim at its log. Journalism and the executive briefing are versioned separately from the analytical replay. [Execution checkpoint](run.json) · [Queries](research/research_queries.sql)
