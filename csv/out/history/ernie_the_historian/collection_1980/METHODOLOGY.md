# Methodology freeze, evidence and discrepancy report

**This edition applies the accepted edition_v2 method, version 2.0, to all 24 clubs.** The league-wide runner imports the existing scoring functions directly and passes the four franchise IDs in each division. The 1980 pilot rows and both dated 1981 comparisons must match the protected pilot amendments, column for column. The immutable edition manifest pins the scripts, formulas, annual evidence and sources. [Approved scoring method](../edition_v2/METHODOLOGY.md) · [Underlying pilot contract](../pilot_v1/METHODOLOGY.md) · [Source fingerprints](../audits/2026-11-30_v1/evidence/input_fingerprints.csv)

## What the scores mean

The historical unit is one player’s contribution to one ABL franchise. The foundation uses official league-200 major-league games from 1972 through the final game on November 1, 1980 and dated honors for those seasons. Club calendars and box scores restore nine regular-season games and two postseason games absent from the league scoreboard. Game identity is year plus native game ID. Player identity is the native numeric ID. A player’s career stints determine the franchise. Spring games and representative teams have separate categories in the source warehouse. “Seattle” is the reader-facing spelling of the Comets’ city. The source also spells it “Seatlle.” Both refer to team 24.

| Category | Implementation |
|---|---|
| Cumulative franchise value | Regular-season native WAR from the primary job in each player–club–season, summed across the club career, then ranked against club peers. Compare batting PA / 300 with pitching outs / 300 for a starter or / 120 for a reliever. Batting wins a tie. |
| Peak | WAR per 600 PA or outs ranked within that season’s position or pitching role. Shrink toward 50 with exposure / (exposure + workload reference). Average the best three observed season estimates, or all if fewer. |
| Longevity | Seasons reaching the role-specific workload with a performance percentile above 50. Rank the count against all franchise candidates. |
| Historical impact | Half regular-season role-relative exceptional-game and fielding evidence, half individual postseason evidence. One game counts at most once per role. A matched series MVP supplies three units for the Grand Series, two for conference and one for division. At six units the career allowance is full. With October score O and capped unit fraction H, the adjustment is 0.35 × H × (100 − O). Awards enter only here. No October opportunity receives 50. |
| Distinctions | Verified major individual awards, All-Star selections and franchise single-season records for HR, hits, steals, pitching strikeouts and saves. Season records credit each type once per player. |

The four sets of weights in that category order are **35/25/15/15/10, 45/35/10/5/5, 25/20/25/20/10 and 25/45/10/10/10**. Percentiles use half the tied values. A missing peak stays visible, with a weighted lower bound, upper bound and neutral midpoint. The 12 single-assumption tests cover the alternate pitching WAR, peak years, workloads, removing October, removing the best cumulative season, relief WHIP, three changes to MVP credit, the pilot game test and removal of fielding. Initial ERA, OPS and all pitching innings use their appropriate native counts. Baseball innings in prose use thirds. The complete thresholds, fielding caps and handling of inherited runners are in the dated amendment. [Full thresholds and normalization](../edition_v2/METHODOLOGY.md)

## Research outside the score

All 17,867 official foundational line scores were scanned in chronological order, independent of ID order. For each half-inning, accumulate runs and track the eventual winner’s largest deficit. Because runs within a half-inning accumulate on only one side, its maximum deficit occurs at a half-inning boundary. The half after the final tied or trailing state is the half of the permanent lead. A home team’s unplayed last half is marked with an asterisk in the readable game directory. Longest games and maximum comebacks include all ties for the season maximum. One representative winning comeback per team and season is selected by deficit, innings and lowest native ID. The game files also include individual complete no-hitters, cycles, all postseason series clinchers and the 1974 tiebreaker. 317 distinct games received player-line and full-log review. Numerical game states establish score and inning. The named hitter responsible for a particular play comes from its log. [Game evidence by season](games/1972.md)

The discovery catalog scans all 2,231 historical players and includes the five club–player pairs who appear only in October for that franchise. Individual career investigations consider single-season contributors, players whose last foundational season predates 1980, retired players at capture, relief specialists, fielding and series honors, no scored individual honors, and players without a club postseason opportunity. In each player–club search the first three by franchise value are recorded where available, with Golden Gloves taking precedence for fielding. Career-trajectory entries record the decline from a prior peak to the last observed club season for top-twelve candidates when it reaches four WAR. Playing time, health, later employment and retirement are separate matters. A person can appear in multiple searches.

The game-performance catalog records all cycles and individual complete no-hitters of nine innings or more, six-hit, three-homer, seven-RBI and 13-total-base games, 15-strikeout starts, long clean relief and multi-threshold October performances. A season maximum, a team development, a trade and a career milestone can each supply a separate discovery. The transaction index records the people actually visible in 581 native trade rows. Some descriptions stop after 255 characters. The catalog identifies partial returns explicitly. When a club chapter measures the subsequent value of an incoming player, it counts only full later calendar seasons with that club. No value from the trade year enters that comparison.

Current-day cards compare the 1981 club leader in each of five record categories with the completed-season high, and show the category with the largest observed fraction of its old record. They also cross-reference an actual prior game where the two players appeared for the same club with an actual 1981 game where they appeared on opposite sides. The method establishes game participation and former teammates. A batter–pitcher confrontation needs its own play-by-play check. A returning player must have appeared for the old club before 1980, played for another club in a subsequent year, missed the old club in 1980, and appeared for it again in 1981. [1981 game references](evidence/connections.json) · [Trade ledger](evidence/trades.json)

<a id="1976-houston-round"></a>

## Correction to the 1976 Houston round

Edition_v2’s Houston article describes Felix Alvarez’s October 17 walk-off double against New York as Game Two of the Grand Series. The date, double and 5–4 Houston win are correct. **The game was Game Two of the ABC Championship Series.** The clubs were in the same conference. The seven boxes reconstruct a 4–3 New York series win ending October 24. The subsequent Grand Series was New York over Atlanta, 4–1, ending October 31. Native game 9385, the 1976 bracket and official title record agree. The archive’s game recap contains a manager’s reference to winning a future Grand Series. It does not label the current matchup as that series.

The scoring function uses Alvarez’s separately corroborated **1979** series MVPs. The 1976 game has no individual award credit. All three protected pilot club boards matched exactly at each cutoff. The consequence is confined to the narrative description. The original version remains intact. [1976 bracket](seasons/1976.md) · [Source series ledger](evidence/series.json) · [Original reading under review](../edition_v2/articles/houston.md)

## Limitations carried forward

- Ten source award rows lack a matching dated native entry, including St. Louis series-award row 1169 in 1972. These earn no definitive credit. The other 62 individual series awards were corroborated.
- Houston and St. Louis each differ by two at-bats between the 1981 team summary and player lines. Individual batter lines agree with opposing pitchers game by game. The bookkeeping cause is open. Affected current denominators remain provisional.
- Native zone data, role-relative comparisons and Golden Gloves identify defensive excellence. The precise conversion of fielding to WAR and overlap with other measures remain unknown. Primary-job WAR can understate a two-way contribution. Pitching WAR and RA9-WAR are separate sensitivity alternatives.
- Missing peak exposure affects 23 foundational club–player rows. In every case even the favorable bound falls below the balanced cut. Close votes elsewhere reflect historical judgment. Exact historical tiebreak priorities, unseen transaction clauses and Marroquin’s postseason eligibility are unresolved.
- A retirement flag describes the capture. An absent 1981 line establishes only that no ABL appearance was found by August 30. No part of the incomplete season determines a foundational selection.

## Verification and replay

From the repository root, the following command reruns the analytical and generated editorial outputs in a new, isolated local directory, compares them with the delivered collection and records elapsed time and memory. It also checks the three protected editions and their source fingerprints. The independent verifier rereads native boxes, season and team stints, raw individual awards and dated series entries. It reconstructs position and role, peaks, category values, uncertainty checks and all four weighted scores across both cutoffs. Handwritten features are checked against their supporting boxes, log extracts and career rows. [Research code](research/validate.py) · [Validation evidence](evidence/validation.json) · [Release manifest](manifest.json)

```powershell
python -B -X utf8 csv/out/history/ernie_the_historian/collection_1980/research/replay_collection.py
```

The six original division jobs checkpoint separately in the progress manifest. Rerunning `research/divisions.py` checks those hashes and skips completed batches. The verified fresh run reports real costs on this machine with the source archives already present. [Division checkpoints](progress.json) · [Reproduction and measured resources](evidence/reproduction.json)

