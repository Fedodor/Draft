# Expanded OpenDota league corpus

The [manifest](../ml/backtest/results/opendota_leagues/manifest.json) records 1,307 ordered Captains Mode league drafts and 13,070 pick decisions. Patch windows use UTC release boundaries from [Valve's patch list](https://www.dota2.com/datafeed/patchnoteslist?language=english). Matches are deduplicated by OpenDota match ID across the entire corpus.

| Patch | UTC window, start inclusive and end exclusive | Drafts | UTC dates represented | Rejected drafts |
| --- | --- | ---: | ---: | ---: |
| 7.41f | 2026-09-15 07:00 to 2026-11-18 08:00 | 1,167 | 59 | 5 |
| 7.42 | 2026-11-18 08:00 to 2026-11-24 08:00 | 70 | 6 | 1 |
| 7.42a | 2026-11-24 08:00 to 2026-12-03 08:00 | 70 | 7 | 0 |

Relative to the 7.42a pilot this adds 1,237 historical matches across two patches. The 7.42a match IDs and draft actions matched the original archived export. Keep the patch partitions and time order when creating train and holdout sets. League matches are the collection population. The corpus preserves ordered picks and bans, match start times and winners without including player account data.

## Collect a patch window

Run from the repository root with Python and `curl` available. Set the UTC start and end to the patch window and the desired cutoff. The collector queries [OpenDota Explorer](https://opendota.apidocumentation.com/#tag/explorer) in week-long slices with pagination on `(start_time, match_id)`.

```bash
python -m ml.backtest.fetch_opendota_drafts \
  --patch 7.42 --start 2026-11-18T08:00:00Z --end 2026-11-24T08:00:00Z \
  --out ml/backtest/data/7.42-drafts.json.gz \
  --players-out ml/backtest/data/7.42-players.json.gz
```

The optional player export contains the player slot, hero, ordered ability upgrades and purchase log. Aggregate it against the matching draft export to measure build coverage. The repository archives the ordered drafts and the manifest. Player logs can be regenerated with the command above.
