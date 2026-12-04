-- Run with SQLite against data/history.sqlite in read-only mode.
-- Every query here is confined to the foundation or the explicitly labeled current check.
-- Bookmarks for team, conference and league-season research.
SELECT * FROM league_season WHERE year BETWEEN 1972 AND 1980 ORDER BY year,conf;
SELECT year,team,name,w,l,rs,ra FROM team WHERE team IN (12,22,23) AND year<=1980 ORDER BY team,year;

-- Canonical native box and log location for the eleven club-calendar recoveries.
SELECT year,gid,day,kind,away,home,ar,hr,source,
       replace(replace(source,'box_scores/','game_logs/'),'game_box_','log_') AS log_member
FROM game WHERE scoreboard=0 ORDER BY year,day,gid;

-- Regular-season batting and pitching remain distinct from October; views aggregate source stints.
SELECT * FROM foundation_franchise_batting WHERE team=12 AND pid=31 ORDER BY kind;
SELECT * FROM foundation_league_pitching WHERE pid=7142;
SELECT * FROM through_1981_08_30_franchise_pitching WHERE pid=7142 ORDER BY team,kind;

-- End-of-season milestone crossing. To resolve the day, count hits forward in the corresponding
-- native club boxes for that year. Distinct seasons and team contributions precede the running sum.
WITH season AS (SELECT year,pid,sum(h) AS hits FROM batting
  WHERE year<=1980 AND kind='regular' GROUP BY year,pid),
running AS (SELECT *,sum(hits) OVER (PARTITION BY pid ORDER BY year) AS total FROM season)
SELECT year,pid,hits,total FROM running WHERE total>=1000 AND total-hits<1000 ORDER BY year,pid;

-- First documented trade involving Alvarez; source_row indexes the first CSV data row as one.
SELECT day,description,source_row FROM movement WHERE description LIKE '%player#4532>%' ORDER BY day;

-- Scan defense by historical franchise and individual position. Show every tied maximum.
WITH career AS (SELECT team,pid,position,sum(ip*3+ipf) AS outs,sum(zr) AS zone
  FROM fielding WHERE year<=1980 AND team IN(12,22,23) AND position>1
  GROUP BY team,pid,position HAVING sum(ip*3+ipf)>=1800),
ranked AS (SELECT *,dense_rank() OVER(PARTITION BY team ORDER BY zone DESC) AS rank FROM career)
SELECT r.*,p.name FROM ranked r JOIN person p USING(pid) WHERE rank=1 ORDER BY team,pid;

-- High-value pitchers with no scored honors. Pure pitching value view, independent of candidate ranking.
WITH eligible AS (SELECT q.team,q.pid,q.war FROM foundation_franchise_pitching q
 WHERE q.kind='regular' AND q.team IN(12,22,23) AND NOT EXISTS
 (SELECT 1 FROM award a WHERE a.year<=1980 AND a.finish=1 AND a.team=q.team AND a.pid=q.pid AND a.code IN(4,5,6,7,9,11,13))),
ranked AS (SELECT *,dense_rank() OVER(PARTITION BY team ORDER BY war DESC) AS rank FROM eligible)
SELECT r.*,p.name FROM ranked r JOIN person p USING(pid) WHERE rank=1 ORDER BY team;

-- October-only participants across all nine seasons.
SELECT pid FROM participation WHERE year<=1980 AND kind='post'
EXCEPT SELECT pid FROM participation WHERE year<=1980 AND kind='regular';

-- Per-year, per-franchise and league-wide records and noteworthy games can be traced to a native box.
SELECT e.*,g.day,g.source FROM event e JOIN game g USING(year,gid)
WHERE e.year=1972 AND e.team IN(12,22,23) ORDER BY e.value DESC,e.gid;

