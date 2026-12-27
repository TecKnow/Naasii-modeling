import numpy as np
import pytest

from naasii.analysis import (
    box_reach_chances,
    crow_wild_chance,
    decision_log,
    die_elimination_chance,
    first_roll_table,
    last_roll_outcomes,
    parse_dice,
    roll_fates,
    roll_score_distribution,
    simulate_crow_roll,
    stop_rate_table,
    survivor_count_distribution,
)
from naasii.game import Scorecard, TurnRules, TurnValues
from naasii.patterns import exact_any_wild_run_probability, exact_any_wild_set_probability
from naasii.solver import solve_turn

SMALL = TurnRules(sides=5, initial_dice=2, added_dice=1, max_rolls=3, min_pattern=2)


def test_parse_dice_accepts_spaces_and_commas():
    assert parse_dice("7, 3 12 3") == (3, 3, 7, 12)
    assert parse_dice("") == ()


@pytest.mark.parametrize("text", ["0", "13", "six", "3.5"])
def test_parse_dice_rejects_bad_faces(text):
    with pytest.raises(ValueError):
        parse_dice(text)


def test_roll_score_distribution_is_a_probability_table():
    for num_dice in (3, 6, 9):
        assert roll_score_distribution(num_dice).sum() == pytest.approx(1.0)


def test_roll_score_distribution_agrees_with_earlier_chapters():
    # With every box open, "can score" means a wild-assisted set or run of 3+.
    for num_dice in (3, 4):
        no_sets = roll_score_distribution(num_dice, Scorecard.from_open([], range(1, 12)))
        no_runs = roll_score_distribution(num_dice, Scorecard.from_open(range(1, 12), []))
        assert 1 - no_sets[0] == pytest.approx(exact_any_wild_run_probability(num_dice, 3))
        assert 1 - no_runs[0] == pytest.approx(exact_any_wild_set_probability(num_dice, 3))


def test_crossing_boxes_never_makes_a_roll_better():
    fresh = roll_score_distribution(5)
    fewer = roll_score_distribution(5, Scorecard.from_open([1, 2], [6]))
    assert fewer[0] >= fresh[0]


def test_box_reach_is_symmetric_and_favours_the_middle():
    sets, runs = box_reach_chances(4)
    assert np.allclose(sets, sets[0])
    assert np.allclose(runs, runs[::-1])
    assert runs[5] > runs[1] > runs[0]


def test_crow_chances_match_hand_calculation():
    assert crow_wild_chance(1) == pytest.approx(1 / 12)
    assert crow_wild_chance(3) == pytest.approx(1 - (11 / 12) ** 3)
    assert die_elimination_chance(1) == pytest.approx(11 / 144)


def test_survivor_distribution_has_the_linearity_mean():
    for rolled, crows in [(2, 1), (5, 2), (6, 3)]:
        chances = survivor_count_distribution(rolled, crows)
        assert chances.sum() == pytest.approx(1.0)
        mean_lost = rolled - float((np.arange(rolled + 1) * chances).sum())
        assert mean_lost == pytest.approx(rolled * die_elimination_chance(crows))


def test_survivor_distribution_matches_simulation():
    chances = survivor_count_distribution(4, 2)
    survivors = simulate_crow_roll(4, 2, 100_000, seed=3)
    simulated = np.bincount(survivors, minlength=5) / 100_000
    assert np.allclose(simulated, chances, atol=0.006)


def test_roll_fates_add_up_and_a_locked_wild_helps():
    bare = roll_fates(4, 2, locked_wilds=0)
    shielded = roll_fates(4, 2, locked_wilds=1)
    assert sum(bare.values()) == pytest.approx(1.0)
    assert sum(shielded.values()) == pytest.approx(1.0)
    assert shielded["crow_wild"] < bare["crow_wild"]


def test_single_die_against_one_crow_by_hand():
    # One white die, one black die: bust on a black 12 unless the white die is a 12
    # (which is then used up, leaving nothing to lock), or when the faces match.
    fates = roll_fates(1, 1)
    assert fates["crow_wild"] == pytest.approx(11 / 144)
    assert fates["nothing_to_lock"] == pytest.approx(1 / 144 + 11 / 144)


def test_last_roll_outcomes_match_solver_value():
    solution = solve_turn(TurnValues(Scorecard.fresh(SMALL)), SMALL)
    result = last_roll_outcomes(solution, (1, 2), 2)
    total = result["bust"] + result["no_score"] + result["points"].sum()
    assert total == pytest.approx(1.0)
    assert result["worth"] == pytest.approx(solution.continue_worth(3, (1, 2), 2))


def test_first_roll_table_covers_every_opening_roll():
    rules = TurnRules(sides=5, initial_dice=3, added_dice=1, max_rolls=3, min_pattern=3)
    solution = solve_turn(TurnValues(Scorecard.fresh(rules)), rules)
    table = first_roll_table(solution)
    assert sum(row["chance"] for row in table) == pytest.approx(1.0)
    worth = sum(row["chance"] * row["worth"] for row in table)
    assert worth == pytest.approx(solution.value)


def test_decision_log_and_stop_rates():
    solution = solve_turn(TurnValues(Scorecard.fresh(SMALL)), SMALL)
    records = decision_log(solution, 200, seed=1)
    assert all(record["roll"] < SMALL.max_rolls for record in records)
    rolls, points, rate, count = stop_rate_table(records, SMALL)
    assert rate.shape == (len(rolls), len(points))
    seen = count > 0
    assert np.all((rate[seen] >= 0) & (rate[seen] <= 1))
