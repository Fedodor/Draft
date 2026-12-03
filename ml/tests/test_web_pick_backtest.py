import json
from argparse import Namespace
from copy import deepcopy

from backtest import web_pick_backtest


def test_replay_excludes_only_bans_and_picks_already_seen(tmp_path, monkeypatch):
    start = "2026-11-24T08:00:00Z"
    cutoff = "2026-11-30T00:00:00Z"
    end = "2026-12-03T00:00:00Z"
    seed = tmp_path / "seed.json"
    seed.write_text(
        json.dumps(
            {
                "patch_version": "7.42a",
                "generated_at": end,
                "provenance": {
                    "patch_start": start,
                    "split_at": cutoff,
                    "end_at": end,
                    "valid_training_matches": 1,
                },
                "meta": [{"hero_id": h, "pickrate": 1 / h} for h in range(1, 25)],
            }
        ),
        encoding="utf-8",
    )
    actions = [{"team": 0, "is_pick": False, "hero_id": 11}]
    actions += [
        {"team": (h - 1) % 2, "is_pick": True, "hero_id": h} for h in range(1, 11)
    ]
    actions += [{"team": 1, "is_pick": False, "hero_id": h} for h in range(12, 21)]
    for i, action in enumerate(actions):
        action["order"] = i
    drafts = tmp_path / "drafts.json"
    drafts.write_text(
        json.dumps(
            {
                "rows": [
                    {
                        "match_id": 100,
                        "game_mode": 2,
                        "start_time": web_pick_backtest.instant(cutoff),
                        "picks_bans": actions,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    requests = []

    def suggest(_url, _seed, payload, eligible):
        requests.append(deepcopy(payload))
        return sorted(eligible)[:3]

    monkeypatch.setattr(web_pick_backtest, "service_picks", suggest)
    report = tmp_path / "report.json"
    web_pick_backtest.evaluate(
        Namespace(
            seed=seed,
            drafts=drafts,
            archived_seed=None,
            url="unused",
            out=report,
        )
    )
    assert len(requests) == 10
    assert requests[0]["banned_hero_ids"] == [11]
    assert 1 in requests[0]["candidate_hero_ids"]
    assert 12 in requests[0]["candidate_hero_ids"]
    assert 11 not in requests[0]["candidate_hero_ids"]
    assert requests[1]["ally_hero_ids"] == []
    assert requests[1]["enemy_hero_ids"] == [1]
    assert 1 not in requests[1]["candidate_hero_ids"]
    assert json.loads(report.read_text())["metrics"]["all"]["rust_fresh_top1"] == 10
