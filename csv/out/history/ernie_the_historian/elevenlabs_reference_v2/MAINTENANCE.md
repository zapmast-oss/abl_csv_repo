# Maintaining the ABL historical reference

The 1972–1980 foundation closes November 1, 1980. The dated reference uses completed games through August 30, 1981. Roster categories use the associated August 31 capture. Dates in these files refer to the ABL baseball calendar.

## Inputs and generation

The generator checks the accepted collection manifest, all 221 original source fingerprints, the prior upload hashes and the read-only historical warehouse. It uses all native franchise stints and separate regular-season and postseason views. Native boxes supply the historical player-game lines. The 1981 game exports supply the extension. The nine milestone metrics reconcile by player, franchise, season and competition before the generator assigns crossing dates.

Run from the repository root with Python 3.12 or newer and the standard library.

~~~powershell
$Reference = 'csv/out/history/ernie_the_historian/elevenlabs_reference_v2'
python -B -X utf8 "$Reference/build_reference.py"
python -B -X utf8 "$Reference/verify_reference.py"
~~~

The first build scans the archives and stores a compressed cache keyed to the source receipts and game parser. A repeat build can reuse that cache. To replay from scratch, supply an empty output directory to both scripts with `--output`. Compare the upload hashes in both manifests. Use the operator checklist attached to the corresponding output directory.

## Advancing the game cutoff

1. Preserve this release and the accepted collection. Stage the new raw exports separately with a dated input receipt and retain the previous capture for replay.
2. Prepare a separately validated warehouse for the new cutoff. Reconcile game scores, player stints and competitions and verify the roster capture date. Record the source fingerprints, date and first and last included game IDs. The current generator is pinned to the August 1981 warehouse and its source register. A later cutoff requires a new dated release configured against those validated inputs, including the new official game counts and corresponding acceptance-test expectations. Editing the cutoff alone cannot advance the warehouse.
3. Regenerate the dated record overlays, milestone crossings and watch, roster and player updates, and the latest Almanac extension against the audited capture. Historical roster labels stay tied to the original capture date. New completed seasons can receive their own set of dated or permanent documents when the collection scope expands.
4. Compare the two release manifests. The comparison uses document names and content hashes. Upload added or changed files and detach only the names retired by the comparison. The six division histories, nine season narratives and foundational reference files are designed to keep their hashes when only the live cutoff advances.

~~~powershell
python -B -X utf8 "$Reference/compare_releases.py" 'path/to/previous/verification.json' 'path/to/new/verification.json'
~~~

## Looking up games

The Markdown Almanac gives chronological results by date, full franchise names, and the native game ID. The local CSV and lookup command can answer exact date, month, franchise or game-key requests. The nine season narratives retain their existing 317 detailed accounts.

~~~powershell
python -B -X utf8 "$Reference/lookup_game.py" --year 1972 --date 1972-04-03
python -B -X utf8 "$Reference/lookup_game.py" --year 1980 --team Houston
python -B -X utf8 "$Reference/lookup_game.py" --year 1972 --id 1 --detail box
python -B -X utf8 "$Reference/lookup_game.py" --year 1981 --id 203 --detail log
~~~

For 1972–1980, native detail comes from the annual ZIP’s box and play-by-play HTML. The 1981 detail uses the completed-game exports and logs. The lookup prints archive members or source lines locally. The upload does not connect ElevenLabs to the repository. Configure a separate game lookup integration if the agent later needs deterministic access to full play-by-play beyond indexed results.

## Statistical and documentary limits

- Record categories and qualification rules are stated in the record book. Rankings compare exact ratios and include ties. The numerical batting and pitching WAR conventions follow the accepted warehouse. Pitching leverage has no approved career aggregation. No single-game claim goes beyond the scanned categories.
- The milestone register covers the published threshold grid. A date is reported when chronological game counts reconcile to the validated stints. When two games on a date can contain the crossing, the record gives the possible game IDs. The watch uses observed totals and eligibility rules at the capture.
- Foundation statistics cover all 2,231 historical players in the accepted directory. Supplemental raw counting fields are tied to their validated stints. Some native fields keep their source labels because the repository lacks a verified interpretation. The available fielding history is position-specific regular-season data. Native arm, framing and zone-rating values have limited historical interpretation.
- The retirement evidence captures dated reports, explicit active-roster flags, retirements at capture, free agents and known affiliations. The reviewed reports did not establish a verified exact effective retirement date. The latest observed ABL appearance, often dated down to the game, is a separate field. The August 30 player totals use validated player lines. Houston and St. Louis each differ by two at-bats in the team-level 1981 summary, as documented in the accepted collection.
- Native histories contain some retired-player news and partial transaction text. Unresolved historical questions, uncorroborated award entries and Marroquin’s formal postseason eligibility carry forward from the accepted collection. The player encyclopedia lists verified major awards. The existing discovery and story files carry additional honors and accounts.

[Upload checklist](UPLOAD_LIST.md) · [Acceptance-test answer key](ACCEPTANCE_TESTS.md) · [Verification and checksums](verification.json) · [Read-back checks](evidence/read_back.json) · [Clean replay](evidence/replay.json)

