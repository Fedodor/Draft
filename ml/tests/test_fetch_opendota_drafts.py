from unittest.mock import Mock

from backtest import fetch_opendota_drafts


def draft(match_id: int, start_time: int) -> dict:
    actions = [
        {
            "hero_id": hero,
            "team": (hero - 1) % 2,
            "order": hero - 1,
            "is_pick": hero <= 10,
        }
        for hero in range(1, 25)
    ]
    return {
        "match_id": match_id,
        "start_time": start_time,
        "radiant_win": True,
        "game_mode": 2,
        "picks_bans": actions,
    }


def test_cursor_preserves_drafts_sharing_a_start_time(monkeypatch):
    monkeypatch.setattr(fetch_opendota_drafts, "PAGE_SIZE", 2)
    valid = [draft(10, 100), draft(12, 100)]
    invalid = draft(11, 100)
    invalid["picks_bans"][1]["hero_id"] = 1
    explorer = Mock()
    explorer.rows.side_effect = [[valid[0], invalid], [valid[1]]]

    rows, rejected = fetch_opendota_drafts.collect_drafts(explorer, 100, 200)

    assert rows == valid
    assert rejected == 1
    assert "(m.start_time, m.match_id) > (100, 11)" in explorer.rows.call_args.args[0]
