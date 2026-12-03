"""Collect ordered OpenDota league drafts in one patch window via Explorer."""

from __future__ import annotations

import argparse
import gzip
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic, sleep

from .web_pick_backtest import instant, ordered_actions

EXPLORER = "https://api.opendota.com/api/explorer"
PAGE_SIZE = 400
WINDOW_SECONDS = 7 * 86400
PLAYER_BATCH = 80


class Explorer:
    def __init__(self) -> None:
        self.next_request = 0.0

    def rows(self, sql: str) -> list[dict]:
        sleep(max(0, self.next_request - monotonic()))
        self.next_request = monotonic() + 1.2
        response = subprocess.run(
            [
                "curl",
                "--fail",
                "--silent",
                "--show-error",
                "--max-time",
                "40",
                "--retry",
                "2",
                "--retry-max-time",
                "55",
                "--get",
                "--data-urlencode",
                f"sql={sql}",
                EXPLORER,
            ],
            check=True,
            stdout=subprocess.PIPE,
        )
        payload = json.loads(response.stdout)
        rows = payload.get("rows")
        if not isinstance(rows, list):
            raise TypeError(f"OpenDota Explorer returned no rows: {payload.get('err')}")
        return rows


def utc(timestamp: int) -> str:
    return datetime.fromtimestamp(timestamp, UTC).isoformat()


def collect_drafts(explorer: Explorer, start: int, end: int) -> tuple[list[dict], int]:
    seen = set()
    drafts = []
    rejected = 0
    for left in range(start, end, WINDOW_SECONDS):
        right = min(left + WINDOW_SECONDS, end)
        last_time, last_id = left, 0
        before = len(drafts)
        while True:
            rows = explorer.rows(f"""
                WITH selected AS (
                    SELECT m.match_id, m.start_time, m.radiant_win, m.game_mode
                    FROM matches m
                    WHERE m.start_time >= {left} AND m.start_time < {right}
                      AND (m.start_time, m.match_id) > ({last_time}, {last_id})
                      AND m.game_mode = 2 AND m.leagueid > 0 AND m.duration >= 600
                      AND EXISTS (SELECT 1 FROM picks_bans b WHERE b.match_id = m.match_id)
                    ORDER BY m.start_time, m.match_id LIMIT {PAGE_SIZE}
                )
                SELECT m.match_id, m.start_time, m.radiant_win, m.game_mode,
                    json_agg(json_build_object('order', b.ord, 'is_pick', b.is_pick,
                        'team', b.team, 'hero_id', b.hero_id) ORDER BY b.ord) AS picks_bans
                FROM selected m JOIN picks_bans b ON b.match_id = m.match_id
                GROUP BY m.match_id, m.start_time, m.radiant_win, m.game_mode
                ORDER BY m.start_time, m.match_id
            """)
            for row in rows:
                match_id, start_time = row["match_id"], row["start_time"]
                if not left <= start_time < right or match_id in seen:
                    raise ValueError(f"Duplicate or out-of-window match {match_id}")
                seen.add(match_id)
                if type(row["radiant_win"]) is not bool or not ordered_actions(row):
                    rejected += 1
                    continue
                drafts.append(row)
            if len(rows) < PAGE_SIZE:
                break
            last_time, last_id = rows[-1]["start_time"], rows[-1]["match_id"]
        print(
            f"{utc(left)} through {utc(right)}: {len(drafts) - before} drafts",
            flush=True,
        )
    return drafts, rejected


def collect_players(explorer: Explorer, drafts: list[dict]) -> list[dict]:
    result = []
    for i in range(0, len(drafts), PLAYER_BATCH):
        batch = drafts[i : i + PLAYER_BATCH]
        ids = ",".join(str(int(row["match_id"])) for row in batch)
        result.extend(
            explorer.rows(f"""
            SELECT match_id, player_slot, hero_id, ability_upgrades_arr, purchase_log
            FROM player_matches WHERE match_id IN ({ids}) ORDER BY match_id, player_slot
        """)
        )
        print(
            f"Player logs requested for {i + len(batch)}/{len(drafts)} drafts",
            flush=True,
        )
    return result


def write_export(path: Path, metadata: dict, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (
        json.dumps({**metadata, "rows": rows}, separators=(",", ":")) + "\n"
    ).encode()
    if path.suffix == ".gz":
        payload = gzip.compress(payload, mtime=0)
    path.write_bytes(payload)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patch", required=True)
    parser.add_argument(
        "--start", required=True, help="Inclusive timestamp with timezone"
    )
    parser.add_argument(
        "--end", required=True, help="Exclusive timestamp with timezone"
    )
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--players-out", type=Path)
    args = parser.parse_args()
    start, end = instant(args.start), instant(args.end)
    if start >= end:
        parser.error("--start must precede --end")
    if args.players_out and args.players_out.resolve() == args.out.resolve():
        parser.error("Drafts and player logs require separate files")
    explorer = Explorer()
    drafts, rejected = collect_drafts(explorer, start, end)
    if not drafts:
        raise ValueError("No valid league drafts in the requested period")
    metadata = {
        "source": "OpenDota Explorer",
        "mode": "Captains Mode",
        "patch": args.patch,
        "start": utc(start),
        "end": utc(end),
        "rejected_drafts": rejected,
    }
    write_export(args.out, metadata, drafts)
    print(f"{len(drafts)} valid drafts, {rejected} rejected", flush=True)
    if args.players_out:
        players = collect_players(explorer, drafts)
        write_export(args.players_out, metadata, players)
        print(f"{len(players)} player records", flush=True)


if __name__ == "__main__":
    main()
