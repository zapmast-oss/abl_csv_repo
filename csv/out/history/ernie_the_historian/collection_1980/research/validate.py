"""Independent collection assurance: sources, raw stints, scores, narratives and stable IDs."""
from common import *
from events import audit,text_of
from verify_scores import prior,honors,pct,MODELS as weights,CATS
from verify_events import native
from math import isclose
from bisect import bisect_left,bisect_right

def near(a,b):assert isclose(float(a),float(b),rel_tol=1e-10,abs_tol=1e-7),(a,b)
def rank(v,x):
    if min(v)==max(v):return 50 if x==v[0] else 100 if x>v[0] else 0
    return 50*(bisect_left(v,x)+bisect_right(v,x))/len(v)
def verify_stints(db):
    yearlines=defaultdict(Counter)
    for fam,fields in (("batting","pa ab h d t hr bb hp sf rbi sb war"),("pitching","outs g gs w l s k er war ra9war")):
        stats=fields.split()
        lookup={r["source_row"]:r for r in db.execute("select * from "+fam)}
        for idx,r in enumerate(audit.raw("players_career_"+fam+"_stats"),1):
            if (r["league_id"]!="200" or r["level_id"]!="1" or r["split_id"] not in ("1","21")
                or r.get("game_id","0")!="0" or not 1972<=int(r["year"])<=1981 or not 1<=int(r["team_id"])<=24):continue
            q=lookup.pop(idx);y,t,p=map(int,(r["year"],r["team_id"],r["player_id"]))
            kind="regular" if r["split_id"]=="1" else "post"
            assert (q["year"],q["team"],q["pid"],q["kind"],q["stint"])==(y,t,p,kind,int(r.get("stint",0)))
            for f in stats:
                near(q[f],r[f])
                yearlines[y,t,p,kind][fam[0]+f]+=float(r[f])
        assert not lookup
    return yearlines
def run():
    start=perf_counter();method=protected()
    db=connect();stats=verify_stints(db)
    assert db.execute("pragma integrity_check").fetchone()[0]=="ok"
    people=dict(db.execute("select pid,name from person"))
    qualified={(r["year"],r["team"]):r for r in db.execute("select * from team")}
    bestpos={};field=Counter()
    for r in db.execute("select * from fielding order by position"):
        k=r["year"],r["team"],r["pid"];n=3*r["ip"]+r["ipf"]
        if k not in bestpos or n>bestpos[k][0]:bestpos[k]=n,r["position"]
    keys=sorted({k[:3] for k in stats}|set(bestpos))
    prod=defaultdict(list);annual=defaultdict(list)
    pos="NA P C 1B 2B 3B SS LF CF RF DH".split()
    for y,t,p in keys:
        b=stats.get((y,t,p,"regular"),{});pa=b.get("bpa",0);o=b.get("pouts",0)
        sp=b.get("pg",0)>0 and b.get("pgs",0)*2>=b["pg"];pref=300 if sp else 120
        pitch=o/pref>pa/300 and o>0
        role=("SP" if sp else "RP") if pitch else pos[bestpos.get((y,t,p),(0,10))[1]]
        if role=="P":role="DH"
        val=b.get("pwar" if pitch else "bwar",0);exp=o if pitch else pa;ref=pref if pitch else 300
        rate=val*600/exp if exp else None
        if rate is not None:prod[y,role].append(rate)
        annual[t,p].append((y,val,exp,ref,rate,role))
    for a in prod.values():a.sort()
    ctx=prior(db);aw,gaps=honors(db)
    award_rows={r["source_row"]:r for r in db.execute("select * from award")}
    checked_awards=0
    for i,q in enumerate(audit.raw("players_awards"),1):
        if i not in award_rows:continue
        r=award_rows[i]
        assert [r[k] for k in ("year","team","pid","code","finish")]==[int(q[k]) for k in ("year","team_id","player_id","award_id","finish")]
        checked_awards+=1
    assert checked_awards==len(award_rows)
    derived={}
    for end in (1980,1981):
        pool=defaultdict(list);metrics={};records=defaultdict(lambda:defaultdict(dict))
        for (y,t,p,kind),s in stats.items():
            if y>end or kind!="regular":continue
            for f in ("bhr","bh","bsb","pk","ps"):records[t][f][y,p]=s[f]
        pts=Counter()
        for t,cols in records.items():
            for f,entries in cols.items():
                high=max(entries.values())
                if high>0:
                    for p in {p for (y,p),v in entries.items() if v==high}:pts[t,p]+=2
        for a in award_rows.values():
            if a["year"]<=end and a["finish"]==1:pts[a["team"],a["pid"]]+={4:3,5:3,6:2,13:2,7:1,11:1,9:1}.get(a["code"],0)
        for t,p in annual:
            s=Counter()
            for y in range(1972,end+1):s.update(stats.get((y,t,p,"post"),{}))
            if s["pouts"]>0 and s["pouts"]/15>s["bpa"]/20:disc,metric,exp,ref="pitch",-27*s["per"]/s["pouts"],s["pouts"],15
            else:
                den=s["bab"]+s["bbb"]+s["bhp"]+s["bsf"]
                metric=(s["bh"]+s["bbb"]+s["bhp"])/den+(s["bh"]+s["bd"]+2*s["bt"]+3*s["bhr"])/s["bab"] if den and s["bab"] else None
                disc,exp,ref="bat",s["bpa"],20
            metrics[t,p]=disc,metric,exp,ref
            if metric is not None:pool[disc].append(metric)
        for v in pool.values():v.sort()
        derived[end]=pts,metrics,pool
    nboards=0;scorecount=0;missing=[];clubs=groups(db);rs0=load_boards("foundation")
    rs_by_scope={key:load_boards(key) for key in ("foundation","extension","frozen")}
    for scope,clubscores in rs_by_scope.items():
        end=1980 if scope=="foundation" else 1981
        for t,rs in clubscores.items():
            anchor=rs0[t] if scope=="frozen" else rs
            pools={k:sorted(float(r[k]) for r in anchor) for k in ("raw_value","sustained","distinction_points")}
            elig={(k[1],k[2]) for k in keys if k[0]<=end and k[1]==t}
            assert elig=={(t,int(r["pid"])) for r in rs} and len(rs)==len(elig)
            for r in rs:
                pid=int(r["pid"]);assert r["name"]==people[pid]
                vals=[];peaks=[];sustained=0
                for y,v,exp,ref,rate,role in annual[t,pid]:
                    if y>end:continue
                    vals.append(v)
                    if rate is None:continue
                    q=rank(prod[y,role],rate);peaks.append(50+(q-50)*exp/(exp+ref));sustained+=int(exp>=ref and q>50)
                near(sum(vals),r["raw_value"]);near(sustained,r["sustained"])
                if peaks:near(mean(sorted(peaks,reverse=True)[:3]),r["peak_greatness"])
                else:assert not r["peak_greatness"]
                for raw,col in (("raw_value","cumulative"),("sustained","longevity"),("distinction_points","distinctions")):near(rank(pools[raw],float(r[raw])),r[col])
                reg=Counter();post=Counter()
                for y in range(1972,end+1):
                    reg.update(stats.get((y,t,pid,"regular"),{}));post.update(stats.get((y,t,pid,"post"),{}))
                for col,k in (("pa","bpa"),("hits","bh"),("hr","bhr"),("saves","ps"),("wins","pw"),("outs","pouts"),("strikeouts","pk"),("rbi","brbi")):near(reg[k],r[col])
                for col,k in (("post_h","bh"),("post_saves","ps"),("post_outs","pouts"),("post_wins","pw")):near(post[k],r[col])
                game,z,g,n=ctx[end,t,pid];near(game,r["rarity"]);near(g,r["role_games"]);near(n,r["exceptional_games"])
                if z is not None:near(z,r["zone_context"])
                regular=(game*4+z)/5 if z is not None else game
                total=sum(v for v,row in aw[t,pid]);near(total,r["series_value"])
                near(derived[end][0][t,pid],r["distinction_points"])
                disc,metric,exp,ref=derived[end][1][t,pid]
                pop=derived[1980 if scope=="frozen" else end][2]
                octo=50 if metric is None else 50+(rank(pop[disc],metric)-50)*exp/(exp+ref)
                near(octo,r["october"]);credit=.35*min(1,total/6)*(100-octo)
                near(regular,r["regular_impact"]);near((regular+octo+credit)/2,r["impact"])
                for m,w in weights.items():
                    score=sum((float(r[c]) if r[c] else 50)*i/100 for c,i in zip(CATS,w))
                    near(score,r[m]);scorecount+=1
                if scope=="foundation" and not peaks:
                    missing.append(dict(team=t,pid=pid,upper=float(r["balanced_hi"]),cut=float(rs[3]["balanced"])))
                nboards+=1
            for m in weights:
                ordered=sorted(rs,key=lambda r:(-float(r[m]),-float(r["raw_value"]),int(r["pid"])))
                assert [int(r[m+"_rank"]) for r in ordered]==list(range(1,len(rs)+1))
    assert all(v["upper"]<v["cut"] for v in missing)
    record=defaultdict(Counter);nregular=npost=0;ngames=0;reviewed=0
    for y in range(1972,1981):
        book=js(ROOT/f"evidence/games/{y}.json");picks={g["gid"]:g for g in book["games"]};gr=defaultdict(list)
        with ZipFile(ARCHIVES/f"almanac_{y}.zip") as z:
            for g in db.execute("select * from game where year=? and kind in ('regular','post') order by day,gid",(y,)):
                blob=z.read(g["source"]);ids,scores=audit.extract_box(blob,y,g["gid"],g["day"])
                assert ids==[g["away"],g["home"]] and scores==[g["ar"],g["hr"]]
                if g["kind"]=="regular":
                    nregular+=1
                    for i,t in enumerate(ids):record[y,t].update(w=int(scores[i]>scores[1-i]),l=int(scores[i]<scores[1-i]),rs=scores[i],ra=scores[1-i])
                else:npost+=1;gr[tuple(sorted(ids))].append(g)
                if g["gid"] in picks:
                    q=picks[g["gid"]];assert sorted(q["batting"]+q["pitching"])==sorted([list(r) for r in native(blob,ids)])
                    play=z.read(q["log"]);plain=text_of(play);assert q["inning_end"] in plain and q["last_batter"] in plain
                    assert all(line in plain for line in q["decisive_half"])
                    reviewed+=1
            for s in book["series"]:
                gg=gr[tuple(sorted((s["winner"],s["loser"])))]
                assert [g["gid"] for g in gg]==s["ids"]
                assert sum((g["away"] if g["ar"]>g["hr"] else g["home"])==s["winner"] for g in gg)==4
            champion=book["series"][-1]["winner"];assert qualified[y,champion]["title"]==1
    assert (nregular,npost,len(record))==(17497,370,216)
    for k,v in record.items():assert all(x==qualified[k][stat] for stat,x in v.items())
    assert db.execute("select count(*) from game where scoreboard=0 and kind in ('regular','post')").fetchone()[0]==11
    d=read(ROOT/"catalog/selections.csv");per=Counter(r["team"] for r in d);assert set(per.values())=={4} and len(per)==24
    departures=[r for r in d if int(r["balanced_rank"])>4];assert [(r["team"],r["pid"]) for r in departures]==[("3","25")]
    approved={12:{8025,196,995,31},22:{4940,6140,122,736},23:{19,5828,4532,7}}
    for t,ids in approved.items():assert {int(r["pid"]) for r in d if int(r["team"])==t}==ids
    assert sum(int(r["top_four_models"])==4 for r in rs0[12][:4])==4
    assert stats[1981,19,7,"regular"]["ps"]==27 and stats.get((1981,23,7,"regular"),{}).get("ps",0)==0
    assert sum(stats.get((y,23,2383,"post"),{}).get("pouts",0) for y in range(1972,1981))==600
    assert sum(stats.get((y,23,2383,"post"),{}).get("pw",0) for y in range(1972,1981))==17
    assert stats[1975,22,153,"regular"]["bh"]==202
    assert len(read(ROOT/"catalog/players.csv"))==2231
    cards=read(ROOT/"catalog/discoveries.csv")
    assert len(cards)==len({c["id"] for c in cards})
    for c in cards:
        for p in filter(None,c["players"].split("|")):assert int(p) in people
        if c["game"]:assert db.execute("select count(*) from game where year=? and gid=?",(int(str(c["period"])[:4]),c["game"])).fetchone()[0]==1
    save(ROOT/"evidence/validation.json",dict(status="passed",protected_method_sha256=method,source_fingerprints=221,regular_games=nregular,postseason_games=npost,
         native_games_in_feature_packets=reviewed,club_seasons=len(record),extension_games=db.execute("select count(*) from game where year=1981 and kind='regular'").fetchone()[0],
         eligible_1980=sum(map(len,rs0.values())),eligible_1981=sum(map(len,rs_by_scope["extension"].values())),candidate_rows_across_three_boards=nboards,
         weighted_scores_recalculated=scorecount,unique_foundation_players=2231,slots=len(d),distinct_selections=len({r["pid"] for r in d}),editorial_departures=departures,
         unmatched_series_rows=gaps,missing_peak_bounds=missing,discovery_entries=len(cards),seconds=round(perf_counter()-start,3)))
if __name__=="__main__":run()

