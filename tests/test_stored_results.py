"""The stored results must stay in step with the solver that produced them."""

import pytest

from naasii.game_values import GAME_VALUES
from naasii.solver import solve_turn
from naasii.strategy_data import STRATEGY_DATA


def test_strategy_sweep_matches_a_fresh_solve():
    stored = {row["bust_worth"]: row for row in STRATEGY_DATA["sweep"]}
    assert stored[1.0]["value"] == pytest.approx(solve_turn().value, abs=1e-9)
    for row in STRATEGY_DATA["sweep"]:
        endings = sum(row["outcomes"][key] for key in ("bust", "no_score", "set", "run"))
        assert endings == pytest.approx(1.0, abs=1e-5)


def test_rules_of_thumb_never_beat_best_play():
    best = STRATEGY_DATA["sweep"][0]["value"]
    for summary in STRATEGY_DATA["rules_of_thumb"].values():
        assert summary["mean_value"] < best


def test_box_prices_are_complete_and_start_at_zero():
    stages = GAME_VALUES["two_players"]["stages"]
    assert sorted(stages, key=int) == [str(n) for n in range(1, 12)]
    for rounds_left in range(1, 11):
        prices = stages[str(rounds_left)]["prices"]
        assert len(prices) == 22
        assert min(prices.values()) == pytest.approx(0.0, abs=1e-12)
    assert stages["11"]["start_worth"] == pytest.approx(11 * solve_turn().value, abs=0.5)


def test_named_cards_and_games_are_present():
    names = [row["name"] for row in GAME_VALUES["named_cards"]]
    assert names[0] == "Fresh scorecard"
    assert GAME_VALUES["named_cards"][0]["value"] == pytest.approx(solve_turn().value, abs=1e-9)
    for label in ("with_prices", "without_prices"):
        games = GAME_VALUES["games"][label]
        assert len(games["points"]) == len(games["nizi"]) == games["games"]


def test_five_player_comparison_is_present():
    rows = GAME_VALUES["five_players"]
    assert len(rows) == 3
    assert all(15 < row["start_worth"] < 25 for row in rows)
