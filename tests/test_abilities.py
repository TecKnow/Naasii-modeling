import numpy as np
import pytest

from naasii.abilities import (
    ability_options,
    play_turn_with_abilities,
    position_worth,
)
from naasii.game import Scorecard, TurnRules, TurnValues
from naasii.solver import solve_turn


@pytest.fixture(scope="module")
def solution():
    return solve_turn()


def by_name(options):
    return {option.ability: option for option in options}


def test_position_worth_matches_the_solver(solution):
    rng = np.random.default_rng(5)
    for _ in range(60):
        roll = int(rng.integers(1, 5))
        room = solution.rules.max_white(roll)
        locked_count = int(rng.integers(0, room - 2)) if roll > 1 else 0
        rolled_count = int(rng.integers(1, room - locked_count + 1))
        locked = tuple(sorted(int(d) for d in rng.integers(1, 13, size=locked_count)))
        rolled = tuple(sorted(int(d) for d in rng.integers(1, 13, size=rolled_count)))
        expected = solution.best_choice(roll, locked, rolled)[1]
        assert position_worth(solution, roll, locked, rolled) == pytest.approx(expected)


def test_fixed_changes_are_worth_the_position_they_lead_to(solution):
    options = by_name(ability_options(solution, 1, (), (3, 7, 11)))
    adjust = options["Adjust"]
    assert adjust.detail == "change an unlocked 11 to 12"
    assert adjust.worth == pytest.approx(position_worth(solution, 1, (), (3, 7, 12)) - 1 / 3)
    assert adjust.gain == pytest.approx(adjust.worth - position_worth(solution, 1, (), (3, 7, 11)))
    wild = options["Wild"]
    assert wild.nizi_cost == 3
    assert wild.worth == pytest.approx(
        max(position_worth(solution, 1, (), dice) for dice in [(7, 11, 12), (3, 11, 12), (3, 7, 12)]) - 1
    )


def test_flip_uses_opposite_faces(solution):
    flip = by_name(ability_options(solution, 3, (4, 5, 6, 12), (1, 1, 8)))["Flip"]
    assert flip.detail == "flip 1 1 to 12 12"
    assert flip.worth == pytest.approx(position_worth(solution, 3, (4, 5, 6, 12), (8, 12, 12)) - 1 / 3)


def test_reroll_averages_over_every_landing(solution):
    reroll = by_name(ability_options(solution, 4, (4, 5, 6), (9,), abilities=("Re-Roll",)))["Re-Roll"]
    average = np.mean([position_worth(solution, 4, (4, 5, 6), (face,)) for face in range(1, 13)])
    assert reroll.worth == pytest.approx(average - 1 / 3)
    assert reroll.dice_thrown == 1


def test_pair_and_score_pay_nizi_back(solution):
    options = by_name(ability_options(solution, 4, (4, 5, 6), (1, 2, 9, 9, 12), eliminated=1))
    assert options["Pair"].worth == pytest.approx(6 + 2 / 3)
    assert options["Pair"].gain == pytest.approx(2 / 3)
    assert options["Score"].worth == pytest.approx(position_worth(solution, 4, (4, 5, 6), (1, 2, 9, 9)) + 1 / 3)
    assert "Evade" in options


def test_small_only_appears_when_nothing_else_scores(solution):
    stuck = by_name(ability_options(solution, 4, (1,), (3, 3, 6, 9, 11)))
    assert stuck["Small"].points == 2
    assert stuck["Small"].worth == pytest.approx(2 - 2 / 3)
    assert "Small" not in by_name(ability_options(solution, 4, (4, 5, 6), (9,)))


def test_repeat_scores_in_a_crossed_off_box():
    card = Scorecard.from_open(range(1, 12), [])
    solution = solve_turn(TurnValues(card))
    repeat = by_name(ability_options(solution, 4, (4, 5, 6, 7), (9,)))["Repeat"]
    assert repeat.points == 4
    assert repeat.worth == pytest.approx(4 - 1)


def test_a_higher_nizi_worth_makes_buying_less_attractive(solution):
    cheap = by_name(ability_options(solution, 1, (), (3, 7, 11)))["Adjust"]
    dear = by_name(ability_options(solution, 1, (), (3, 7, 11), nizi_worth=1.0))["Adjust"]
    assert dear.gain == pytest.approx(cheap.gain - 2 / 3)


def test_simulated_turns_respect_the_purse_and_beat_plain_play():
    rules = TurnRules(sides=6, initial_dice=3, added_dice=1, max_rolls=3, min_pattern=3)
    solution = solve_turn(TurnValues(Scorecard.fresh(rules)), rules)
    rng = np.random.default_rng(11)
    broke = [play_turn_with_abilities(solution, rng, nizi_available=0) for _ in range(300)]
    assert all(not turn["bought"] for turn in broke)
    free = [play_turn_with_abilities(solution, rng) for _ in range(3000)]
    assert np.mean([turn["value"] for turn in free]) > solution.value
    assert all(turn["white_dice_thrown"] >= rules.initial_dice for turn in free)
