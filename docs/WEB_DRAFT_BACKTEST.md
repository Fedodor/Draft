# Web draft snapshot and backtest for 7.42a

The candidate is in [`web_7.42a_seed.json.gz`](../ml/backtest/results/web_7.42a_seed.json.gz). It uses 7,200 ranked All Pick lineups from OpenDota between the release of 7.42a on 2026-11-24 at 08:00 UTC and the training cutoff on 2026-11-30 at 00:00 UTC. It covers 126 heroes, 6,028 ordered opponent pairs with at least 20 games, and 637 ally pairs with at least 50 games. The current service roster lacks Brewmaster. He appeared in 122 of the training games.

## Held-out Captains Mode results

The archived [draft export](../ml/backtest/results/web_7.42a_drafts.json.gz) has 70 league matches from the same patch. Before the cutoff, 41 drafts provide the Captains Mode popularity baseline. The remaining 29 drafts provide 290 evaluation states. The replay scores the side on turn using only prior picks and bans and supplies the same available pool to every method. Five held-out picks fell outside the service roster. They count as misses for every method.

| Method | Top 1 | Top 3 |
| --- | ---: | ---: |
| Rust, shipped 7.41 snapshot | 5 / 290 (1.72%) | 6 / 290 (2.07%) |
| Rust, candidate 7.42a snapshot | 0 / 290 (0.00%) | 15 / 290 (5.17%) |
| Popularity, same ranked All Pick matches as the candidate snapshot | 0 / 290 (0.00%) | 12 / 290 (4.14%) |
| Popularity, earlier Captains Mode matches on 7.42a | 17 / 290 (5.86%) | 43 / 290 (14.83%) |

The [machine-readable report](../ml/backtest/results/web_7.42a.json) includes a breakdown for picks 1–2, 3–6, and 7–10. All 29 held-out drafts are from December 2 UTC. The result is a mode-specific pilot for pick agreement on that sample. OpenDota public lineups contain the final team compositions. This evaluation uses captured ordered Captains Mode actions and leaves All Pick pick agreement unevaluated.

Keep the 7.42a snapshot as a candidate. The next comparison needs more disjoint Captains Mode dates and a Captains Mode-trained snapshot, so the contextual ranking and popularity baseline can use the same mode and training period. The runtime default stays on the shipped snapshot while the two are evaluated.

The [expanded league corpus](OPENDOTA_LEAGUE_CORPUS.md) includes two earlier patches for chronological validation.

## Replay the archived comparison

From the repository root, unpack the candidate and copy the roster into the same directory:

```bash
mkdir -p ml/backtest/data/seed-7.42a
cp infrastructure/seeders/heroes.json ml/backtest/data/seed-7.42a/
gzip -dc ml/backtest/results/web_7.42a_seed.json.gz > ml/backtest/data/seed-7.42a/scoring_seed.json
```

Start the candidate and archived services in two terminals:

```bash
DRAFT_SEED_DIR=ml/backtest/data/seed-7.42a DRAFT_LISTEN_ADDR=127.0.0.1:8090 \
  cargo run --locked --manifest-path crates/draft-service/Cargo.toml
```

```bash
DRAFT_SEED_DIR=infrastructure/seeders DRAFT_LISTEN_ADDR=127.0.0.1:8091 \
  cargo run --locked --manifest-path crates/draft-service/Cargo.toml
```

Run the comparison from a third terminal:

```bash
python -m ml.backtest.web_pick_backtest replay \
  --seed ml/backtest/data/seed-7.42a/scoring_seed.json \
  --drafts ml/backtest/results/web_7.42a_drafts.json.gz \
  --archived-seed infrastructure/seeders/scoring_seed.json \
  --archived-url http://127.0.0.1:8091 \
  --out ml/backtest/data/web_7.42a_replay.json
```

## Rebuild a candidate from public lineups

The training exports came from [OpenDota Explorer](https://opendota.apidocumentation.com/#tag/explorer). Query each of the six consecutive 24-hour windows from `1795507200`, capping the last window at `1795996800`. Save the Explorer JSON responses as `public_train_0.json` through `public_train_5.json`. The candidate records the SHA‑256 of each original response. OpenDota can add historical matches after a query runs.

```sql
SELECT match_id, start_time, radiant_win, radiant_team, dire_team
FROM public_matches
WHERE start_time >= :window_start AND start_time < :window_end
  AND game_mode = 22 AND lobby_type = 7 AND duration >= 900
ORDER BY match_id DESC
LIMIT 1200;
```

Use the existing ML environment for candidate generation. The command reuses the scoring seed's win-rate shrinkage and pair thresholds.

```bash
python -m ml.backtest.web_pick_backtest seed \
  --training ml/backtest/data/public_train_*.json \
  --patch 7.42a --patch-start 2026-11-24T08:00:00Z \
  --split-at 2026-11-30T00:00:00Z --end-at 2026-12-03T00:00:00Z \
  --generated-at 2026-12-03T09:52:51Z \
  --out ml/backtest/data/seed-7.42a/scoring_seed.json
```
