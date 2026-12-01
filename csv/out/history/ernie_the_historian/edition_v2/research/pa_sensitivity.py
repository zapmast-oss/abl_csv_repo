"""Test the two disputed current PA against Houston's amended fourth slot."""
from events import DATA,ROOT,connect,save
from scoring import Amendment

def run():
    with connect() as db:
        a=Amendment(db)
        _,anchors=a.score(1980,(23,))
        results=[]
        for (y,t,p),parts in a.study.b.items():
            if (y,t)!=(1981,23) or parts.get("regular",{}).get("pa",0)<2:continue
            rec=parts["regular"];rec["pa"]-=2
            try:
                a.seasons=a.study.season_rows(1981,"primary")
                a.rarity=a.rate_rows()
                trial={"hypothetical_player":p}
                for name,refs in (("extension",None),("frozen",anchors)):
                    out,_=a.score(1981,(23,),anchors=refs)
                    trial[name]={"top_four":[r["pid"] for r in out[:4]],"fourth_minus_fifth":out[3]["balanced"]-out[4]["balanced"]}
                results.append(trial)
            finally:
                rec["pa"]+=2
        assert len(results)==21
        save(DATA/"1981_pa_sensitivity.json",results)
if __name__=="__main__":run()

