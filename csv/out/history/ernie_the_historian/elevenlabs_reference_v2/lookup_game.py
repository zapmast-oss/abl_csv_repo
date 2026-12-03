"""Search the local ABL Almanac or retrieve native evidence by season and game ID."""
import argparse
from zipfile import ZipFile
from reference_common import ROOT,ARCHIVES,RAW,raw,read

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year",type=int,required=True)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--id",type=int,help="Native game ID in the selected year")
    group.add_argument("--date",help="Date or month prefix such as 1972-04-03 or 1972-04")
    group.add_argument("--team",help="Franchise name or unique portion such as Philadelphia")
    parser.add_argument("--detail",choices=("box","log"),help="Print the native HTML archive member or 1981 source lines")
    args=parser.parse_args()
    if args.detail and args.id is None:parser.error("use --id with --detail")
    matches=[]
    for r in raw(ROOT/"evidence/games.csv"):
        if int(r["year"])!=args.year:continue
        if args.id is not None and int(r["native_game_id"])!=args.id:continue
        if args.date and not r["date"].startswith(args.date):continue
        if args.team and args.team.casefold() not in (r["away"]+" "+r["home"]).casefold():continue
        matches.append(r)
    if not matches:parser.exit(1,"No game matches those inputs.\n")
    if args.detail:
        assert len(matches)==1
        g=matches[0];gid=g["native_game_id"]
        if args.year<=1980:
            member=g[args.detail+"_source"]
            with ZipFile(ARCHIVES/f"almanac_{args.year}.zip") as z:
                print(z.read(member).decode("utf8"))
        elif args.detail=="log":
            for row in raw(RAW/"game_logs.csv"):
                if row["game_id"]==gid:print(row["text"])
        else:
            print(f'{g["away"]} {g["away_runs"]}, {g["home"]} {g["home_runs"]}')
            for fam,filename,split in (("batting","players_game_batting","0"),("pitching","players_game_pitching_stats","1")):
                print(fam)
                for row in raw(RAW/(filename+".csv")):
                    if (row["game_id"],row["year"],row["league_id"],row["split_id"])==(gid,"1981","200",split):
                        print(row)
        return
    for g in matches:
        print(f"{g['date']} | {g['away']} {g['away_runs']}, {g['home']} {g['home_runs']} | {g['competition']} "
              f"{g['series_round']} | {g['innings']} innings | {g['year']}/{g['native_game_id']}")
        if args.id is not None:
            if args.year<=1980:print(f"Archive: {ARCHIVES/f'almanac_{args.year}.zip'}")
            print("Box:",g["box_source"],"| Log:",g["log_source"])
if __name__=="__main__":main()

