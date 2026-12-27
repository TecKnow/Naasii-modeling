import itertools

import numpy as np
import pytest

from naasii.game import (
    Scorecard,
    TurnRules,
    TurnValues,
    best_option,
    simulate_turns,
)
from naasii.solver import (
    dice_space,
    reference_turn_value,
    solve_turn,
    stop_table,
    survivor_coefficients,
)

SMALL_RULES = [
    TurnRules(sides=4, initial_dice=2, added_dice=1, max_rolls=3, min_pattern=2),
    TurnRules(sides=5, initial_dice=2, added_dice=1, max_rolls=3, min_pattern=2),
    TurnRules(sides=4, initial_dice=2, added_dice=2, max_rolls=3, min_pattern=3),
    TurnRules(sides=3, initial_dice=1, added_dice=1, max_rolls=4, min_pattern=2),
]


def _value_cases(rules):
    return [
        TurnValues(Scorecard.fresh(rules)),
        TurnValues(Scorecard.from_open([1], [2]), bust=-0.5, no_score=0.25),
        TurnValues(
            Scorecard.fresh(rules),
            bust=0.3,
            set_prices={1: 0.7, 2: 0.2},
            run_prices={1: 0.4, 3: 1.1},
        ),
    ]


@pytest.fixture(scope="module")
def standard_solution():
    return solve_turn(track_outcomes=True)


@pytest.mark.parametrize("rules", SMALL_RULES)
def test_solver_matches_outcome_by_outcome_reference(rules):
    for values in _value_cases(rules):
        expected = reference_turn_value(values, rules)
        assert solve_turn(values, rules).value == pytest.approx(expected, abs=1e-10)


def test_outcome_chances_add_up_on_small_game():
    rules = SMALL_RULES[0]
    outcomes = solve_turn(rules=rules, track_outcomes=True).outcomes
    endings = outcomes["bust"] + outcomes["no_score"] + outcomes["set"] + outcomes["run"]
    assert endings == pytest.approx(1.0, abs=1e-6)
    assert sum(v for k, v in outcomes.items() if k.startswith("ends_")) == pytest.approx(
        1.0, abs=1e-6
    )


def test_dice_space_round_trips_and_counts_groups():
    space = dice_space(12, 9)
    assert space.n == 293_930  # C(21, 9) groups of at most nine d12s
    for dice in [(), (12,), (3, 3, 7), (1, 2, 3, 4, 5, 6, 7, 8, 9)]:
        assert space.dice(space.index(dice)) == dice
    assert space.dice(space.add[space.index((3, 7)), 4]) == (3, 5, 7)
    assert space.dice(space.drop_wild[2][space.index((4, 12, 12))]) == (4,)


def test_stop_table_matches_rules_engine_on_random_groups():
    values = TurnValues(
        Scorecard.from_open([1, 4, 8, 11], [2, 3, 9]),
        set_prices={4: 0.5, 8: 1.25},
        run_prices={3: 0.75},
    )
    rules = TurnRules()
    space = dice_space(12, 9)
    table = stop_table(space, values, rules)
    rng = np.random.default_rng(7)
    for index in rng.integers(0, space.n, size=400):
        best = best_option(space.dice(int(index)), values, rules)
        if best is None:
            assert not np.isfinite(table.worth[index])
        else:
            option, worth = best
            assert table.worth[index] == pytest.approx(worth)
            assert table.points[index] == option.size
            assert bool(table.is_run[index]) == (option.kind == "run")


@pytest.mark.parametrize("rolled,crows", [(2, 0), (3, 1), (4, 2), (5, 3)])
def test_survivor_chances_sum_to_one(rolled, crows):
    rules = TurnRules()
    space = dice_space(12, 9)
    coef = survivor_coefficients(rules, rolled, crows)
    rows = np.arange(space.cum[rolled])
    chance = space.arrangements[rows] * coef[space.size[rows], space.distinct_plain[rows]]
    assert chance.sum() == pytest.approx(1.0)


def test_survivor_chances_match_enumeration():
    rules = TurnRules(sides=4, initial_dice=2, added_dice=1, max_rolls=3, min_pattern=2)
    coef = survivor_coefficients(rules, 3, 2)
    space = dice_space(4, 4)
    counted: dict[tuple, int] = {}
    for white in itertools.product(range(1, 5), repeat=3):
        for black in itertools.product(range(1, 4), repeat=2):
            survivors = tuple(sorted(d for d in white if d not in black))
            counted[survivors] = counted.get(survivors, 0) + 1
    for survivors, ways in counted.items():
        index = space.index(survivors)
        chance = space.arrangements[index] * coef[len(survivors), space.distinct_plain[index]]
        assert chance == pytest.approx(ways / (4**3 * 3**2))


def test_standard_turn_value_is_stable(standard_solution):
    assert standard_solution.value == pytest.approx(4.1901583223, abs=1e-8)


def test_standard_outcomes_are_a_probability_table(standard_solution):
    outcomes = standard_solution.outcomes
    endings = outcomes["bust"] + outcomes["no_score"] + outcomes["set"] + outcomes["run"]
    assert endings == pytest.approx(1.0, abs=1e-5)
    scored = sum(v for k, v in outcomes.items() if k.startswith("points_"))
    assert scored == pytest.approx(outcomes["set"] + outcomes["run"], abs=1e-5)
    worth = (
        standard_solution.expected_points
        + outcomes["bust"] * 1.0
        + outcomes["no_score"] * 4 / 3
    )
    assert worth == pytest.approx(standard_solution.value, abs=1e-4)


def test_best_choice_is_at_least_as_good_as_stopping(standard_solution):
    choices = standard_solution.choices(1, (), (5, 6, 7))
    assert dict(choices)["stop"] == 3.0
    assert choices[0][1] >= 3.0
    assert choices == sorted(choices, key=lambda item: -item[1])


def test_last_roll_only_offers_stopping(standard_solution):
    assert standard_solution.choices(4, (5, 6, 7), (8, 2)) == [("stop", 4.0)]
    assert standard_solution.choices(4, (1, 5, 9), (3,)) == [("stop", 4 / 3)]


def test_simulated_best_play_agrees_with_exact_value(standard_solution):
    summary = simulate_turns(standard_solution.policy(), 4000, seed=11)
    # One turn's worth has a standard deviation of about 2, so the average of
    # 4000 turns should land within about 0.13 of the exact value.
    assert summary["mean_value"] == pytest.approx(standard_solution.value, abs=0.13)
    assert summary["bust_rate"] == pytest.approx(
        standard_solution.outcomes["bust"], abs=0.03
    )


def test_losing_boxes_never_helps():
    rules = SMALL_RULES[1]
    full = solve_turn(TurnValues(Scorecard.fresh(rules)), rules).value
    fewer = solve_turn(TurnValues(Scorecard.from_open([1, 2], [3])), rules).value
    assert fewer <= full + 1e-12


def test_whole_number_settings_behave_like_decimals():
    rules = SMALL_RULES[0]
    card = Scorecard.fresh(rules)
    whole = solve_turn(TurnValues(card, bust=1, no_score=2), rules).value
    decimal = solve_turn(TurnValues(card, bust=1.0, no_score=2.0), rules).value
    assert whole == decimal
