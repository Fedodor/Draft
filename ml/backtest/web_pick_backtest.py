"""Build a patch-scoped web snapshot and replay held-out Captains Mode picks.

Run from the repository root with ``python -m ml.backtest.web_pick_backtest``.
Input files are OpenDota Explorer responses. See docs/WEB_DRAFT_BACKTEST.md.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime
from itertools import combinations, product
from pathlib import Path
from urllib.request import Request, urlopen


def instant(value: str) -> int:
    parsed = datetime.fromisoformat(value)
    if parsed.utcoffset() is None:
        raise ValueError(f"A timezone is required for {value}")
    return int(parsed.timestamp())


def read_export(path: Path) -> list[dict]:
    content = path.read_bytes()
    if path.suffix == ".gz":
        content = gzip.decompress(content)
    rows = json.loads(content)["rows"]
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"No OpenDota rows in {path}")
    return rows


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8")


def make_seed(args: argparse.Namespace) -> None:
    from pandas import DataFrame

    from ml.training.export_scoring_seed import (
        MIN_MATCHUP_GAMES,
        MIN_SYNERGY_GAMES,
        build_meta_rows,
    )

    start, split, end = map(instant, (args.patch_start, args.split_at, args.end_at))
    if not start < split < end or instant(args.generated_at) < end:
        raise ValueError(
            "Expected patch start < training cutoff < evaluation end <= generation time"
        )
    hero_ids = {
        row["id"] for row in json.loads(args.heroes.read_text(encoding="utf-8"))
    }
    matches = {}
    for path in args.training:
        for row in read_export(path):
            if not start <= row["start_time"] < split:
                raise ValueError(
                    f"Training match {row['match_id']} is outside the patch training window"
                )
            previous = matches.setdefault(row["match_id"], row)
            if previous != row:
                raise ValueError(f"Conflicting records for match {row['match_id']}")

    games, wins, against_games, against_wins, with_games, with_wins = (
        Counter() for _ in range(6)
    )
    unknown: Counter = Counter()
    valid = 0
    for row in matches.values():
        radiant, dire = row["radiant_team"], row["dire_team"]
        if not isinstance(radiant, list) or not isinstance(dire, list):
            continue
        ids = radiant + dire
        if (
            len(radiant) != 5
            or len(dire) != 5
            or any(type(hero) is not int or hero <= 0 for hero in ids)
            or len(set(ids)) != 10
            or type(row["radiant_win"]) is not bool
        ):
            continue
        unknown.update(set(ids) - hero_ids)
        radiant = sorted(set(radiant) & hero_ids)
        dire = sorted(set(dire) & hero_ids)
        valid += 1
        for team, opponent, won in (
            (radiant, dire, row["radiant_win"]),
            (dire, radiant, not row["radiant_win"]),
        ):
            games.update(team)
            with_games.update(combinations(team, 2))
            against_games.update(product(team, opponent))
            if won:
                wins.update(team)
                with_wins.update(combinations(team, 2))
                against_wins.update(product(team, opponent))
    if not valid:
        raise ValueError("No valid ranked lineups in training files")

    winrate = {hero: wins[hero] / count for hero, count in games.items()}
    meta = build_meta_rows(
        DataFrame(
            [
                {
                    "hero_id": hero,
                    "games": count,
                    "wins": wins[hero],
                    "winrate": winrate[hero],
                }
                for hero, count in games.items()
            ],
            columns=["hero_id", "games", "wins", "winrate"],
        ),
        sorted(games),
        dict(games),
        valid,
    )
    matchups = []
    for (hero, enemy), count in sorted(against_games.items()):
        if count >= MIN_MATCHUP_GAMES:
            rate = against_wins[hero, enemy] / count
            matchups.append(
                {
                    "hero_id": hero,
                    "vs_hero_id": enemy,
                    "games": count,
                    "winrate": rate,
                    "advantage": rate - 0.5,
                }
            )
    synergies = []
    for (hero, ally), count in sorted(with_games.items()):
        if count >= MIN_SYNERGY_GAMES:
            rate = with_wins[hero, ally] / count
            expected = (winrate[hero] + winrate[ally]) / 2
            synergies.append(
                {
                    "hero_id": hero,
                    "with_hero_id": ally,
                    "games": count,
                    "winrate": rate,
                    "synergy": max(-0.5, min(0.5, rate - expected)),
                }
            )
    write_json(
        args.out,
        {
            "generated_at": args.generated_at,
            "patch_version": args.patch,
            "sources": [
                "OpenDota Explorer public_matches, ranked All Pick (game_mode=22, lobby_type=7)"
            ],
            "minimum_games": {
                "matchup": MIN_MATCHUP_GAMES,
                "synergy": MIN_SYNERGY_GAMES,
            },
            "provenance": {
                "patch_start": args.patch_start,
                "split_at": args.split_at,
                "end_at": args.end_at,
                "valid_training_matches": valid,
                "rejected_training_matches": len(matches) - valid,
                "training_exports": {
                    path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in args.training
                },
                "unknown_training_hero_picks": dict(sorted(unknown.items())),
            },
            "meta": meta,
            "matchups": matchups,
            "synergies": synergies,
        },
    )
    print(
        f"{valid} training matches, {len(meta)} heroes, {len(matchups)} matchups, {len(synergies)} synergies"
    )


def ordered_actions(row: dict) -> list[dict] | None:
    actions = row["picks_bans"]
    if row["game_mode"] != 2 or not actions or len(actions) not in (20, 24):
        return None
    if any(
        type(action["order"]) is not int
        or type(action["team"]) is not int
        or action["team"] not in (0, 1)
        or type(action["is_pick"]) is not bool
        or type(action["hero_id"]) is not int
        or action["hero_id"] <= 0
        for action in actions
    ):
        return None
    actions = sorted(actions, key=lambda a: a["order"])
    picks = Counter(action["team"] for action in actions if action["is_pick"])
    if (
        [a["order"] for a in actions] != list(range(len(actions)))
        or picks != {0: 5, 1: 5}
        or len({a["hero_id"] for a in actions}) != len(actions)
    ):
        return None
    return actions


def service_picks(url: str, seed: dict, payload: dict, eligible: set[int]) -> list[int]:
    request = Request(
        url.rstrip("/") + "/suggestions",
        json.dumps(payload).encode(),
        {"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=5) as response:
        result = json.load(response)
    coverage = result["coverage"]
    if (
        coverage["patch"],
        coverage["generated_at"],
        coverage["eligible_hero_count"],
    ) != (
        seed["patch_version"],
        seed["generated_at"],
        len(eligible),
    ):
        raise ValueError(
            f"Scoring service {url} is using a different snapshot or roster"
        )
    ids = [row["hero_id"] for row in result["candidates"]]
    if (
        len(ids) != min(3, len(eligible))
        or len(set(ids)) != len(ids)
        or set(ids) - eligible
    ):
        raise ValueError(f"Scoring service {url} returned an invalid shortlist")
    return ids


def evaluate(args: argparse.Namespace) -> None:
    seed = json.loads(args.seed.read_text(encoding="utf-8"))
    provenance = seed["provenance"]
    start, split, end = map(
        instant,
        (provenance["patch_start"], provenance["split_at"], provenance["end_at"]),
    )
    archived = None
    if args.archived_seed:
        archived = json.loads(args.archived_seed.read_text(encoding="utf-8"))
    popularity = {row["hero_id"]: row["pickrate"] for row in seed["meta"]}
    pool = set(popularity)
    if archived:
        pool &= {row["hero_id"] for row in archived["meta"]}
    train, test = [], []
    match_ids = set()
    rejected = 0
    for row in sorted(
        read_export(args.drafts), key=lambda r: (r["start_time"], r["match_id"])
    ):
        if not start <= row["start_time"] < end or row["match_id"] in match_ids:
            raise ValueError("Draft export contains a duplicate or out-of-window match")
        match_ids.add(row["match_id"])
        actions = ordered_actions(row)
        if not actions:
            rejected += 1
            continue
        (train if row["start_time"] < split else test).append(actions)
    if not test or not pool:
        raise ValueError(
            "Evaluation requires held-out drafts and a nonempty common roster"
        )
    cm_popularity = Counter(
        a["hero_id"] for actions in train for a in actions if a["is_pick"]
    )
    metrics = defaultdict(Counter)
    for actions in test:
        teams: list[list[int]] = [[], []]
        banned: list[int] = []
        pick_number = 0
        for action in actions:
            hero = action["hero_id"]
            if not action["is_pick"]:
                banned.append(hero)
                continue
            side = action["team"]
            pick_number += 1
            phase = (
                "picks_1_2"
                if pick_number <= 2
                else "picks_3_6"
                if pick_number <= 6
                else "picks_7_10"
            )
            eligible = pool.difference(banned, teams[0], teams[1])
            payload = {
                "ally_hero_ids": teams[side],
                "enemy_hero_ids": teams[1 - side],
                "banned_hero_ids": banned,
                "candidate_hero_ids": sorted(eligible),
            }
            ranked = {
                "rust_fresh": service_picks(args.url, seed, payload, eligible),
                "popularity_all_pick": sorted(
                    eligible, key=lambda idx: (-popularity[idx], idx)
                )[:3],
            }
            if train:
                ranked["popularity_captains_mode"] = sorted(
                    eligible, key=lambda idx: (-cm_popularity[idx], idx)
                )[:3]
            if archived:
                ranked["rust_archived"] = service_picks(
                    args.archived_url, archived, payload, eligible
                )
            for group in ("all", phase):
                count = metrics[group]
                count["picks"] += 1
                count["covered_targets"] += hero in eligible
                for name, result in ranked.items():
                    count[f"{name}_top1"] += bool(result and hero == result[0])
                    count[f"{name}_top3"] += hero in result
            teams[side].append(hero)
    report = {
        "patch": seed["patch_version"],
        "training_cutoff": provenance["split_at"],
        "test_end": provenance["end_at"],
        "mode": "Captains Mode",
        "candidate_roster_size": len(pool),
        "all_pick_training_matches": provenance["valid_training_matches"],
        "captains_mode_training_matches": len(train),
        "held_out_matches": len(test),
        "invalid_drafts": rejected,
        "metrics": {group: dict(count) for group, count in metrics.items()},
        "draft_export_sha256": hashlib.sha256(args.drafts.read_bytes()).hexdigest(),
    }
    write_json(args.out, report)
    print(json.dumps(report, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    seed = commands.add_parser("seed")
    seed.add_argument(
        "--heroes", type=Path, default=Path("infrastructure/seeders/heroes.json")
    )
    seed.add_argument("--training", type=Path, nargs="+", required=True)
    for option in ("patch", "patch-start", "split-at", "end-at", "generated-at"):
        seed.add_argument(f"--{option}", required=True)
    seed.add_argument("--out", type=Path, required=True)
    seed.set_defaults(run=make_seed)
    replay = commands.add_parser("replay")
    replay.add_argument("--seed", type=Path, required=True)
    replay.add_argument("--drafts", type=Path, required=True)
    replay.add_argument("--url", default="http://127.0.0.1:8090")
    replay.add_argument("--archived-seed", type=Path)
    replay.add_argument("--archived-url")
    replay.add_argument("--out", type=Path, required=True)
    replay.set_defaults(run=evaluate)
    args = parser.parse_args()
    if args.command == "replay" and bool(args.archived_seed) != bool(args.archived_url):
        parser.error("--archived-seed and --archived-url must be supplied together")
    args.run(args)


if __name__ == "__main__":
    main()
