import numpy as np
import pytest

from naasii.game import (
    Scorecard,
    TurnRules,
    TurnState,
    TurnValues,
    best_option,
    cautious_policy,
    greedy_roller_policy,
    make_chaser_policy,
    play_turn,
    resolve_roll,
    scoring_options,
    simulate_turns,
    sub_multisets,
)
from naasii.testing import SequenceRng

FRESH = Scorecard.fresh()


def _options(dice, scorecard=FRESH):
    return {(o.kind, o.box): o.size for o in scoring_options(dice, scorecard)}


def test_set_counts_matching_dice_plus_wilds():
    assert _options((8, 8, 8, 12, 12))[("set", 8)] == 5


def test_three_wilds_can_be_a_set_of_any_open_number():
    options = _options((12, 12, 12))
    assert all(options[("set", face)] == 3 for face in range(1, 12))


def test_run_may_cross_any_box_it_contains():
    options = _options((8, 9, 10, 11))
    assert {box for kind, box in options if kind == "run"} == {8, 9, 10, 11}
    assert options[("run", 9)] == 4


def test_run_ignores_duplicates_and_does_not_wrap():
    assert _options((1, 2, 2, 2, 11)) == {("set", 2): 3}
    assert _options((1, 2, 11)) == {}


def test_wild_fills_a_gap_or_extends_a_run():
    assert _options((4, 6, 12))[("run", 5)] == 3
    assert _options((4, 5, 12))[("run", 3)] == 3
    assert _options((4, 5, 12))[("run", 6)] == 3


def test_rules_example_of_nine_dice_that_cannot_score():
    assert scoring_options((1, 2, 2, 4, 6, 7, 9, 9, 11), FRESH) == []


def test_crossed_off_boxes_are_not_offered():
    card = FRESH.without_set(8).without_run(9).without_run(10)
    options = _options((8, 8, 8, 9, 10), card)
    assert ("set", 8) not in options
    assert options == {("run", 8): 3}


def test_best_option_respects_box_prices():
    values = TurnValues(FRESH, set_prices={8: 2.5})
    option, worth = best_option((8, 8, 8, 8, 5, 6, 7), values)
    assert (option.kind, option.size) == ("run", 4)
    assert worth == 4


def test_crow_die_eliminates_only_dice_just_rolled():
    outcome = resolve_roll(locked=(3, 3), white=(3, 5, 7), black=(3,))
    assert not outcome.busted
    assert outcome.locked == (3, 3)
    assert outcome.rolled == (5, 7)
    assert outcome.eliminated == (3,)


def test_crow_wild_busts_without_a_white_wild():
    assert resolve_roll((3, 3), (5, 7), (12,)).busted


def test_locked_wild_is_given_up_before_a_rolled_one():
    outcome = resolve_roll((3, 12), (5, 12), (12,))
    assert not outcome.busted
    assert outcome.locked == (3,)
    assert outcome.rolled == (5, 12)
    assert outcome.sacrificed_wilds == 1


def test_two_crow_wilds_need_two_white_wilds():
    assert resolve_roll((12,), (4, 5), (12, 12)).busted
    outcome = resolve_roll((12,), (4, 12), (12, 12))
    assert not outcome.busted
    assert (outcome.locked, outcome.rolled) == ((), (4,))


def test_bust_when_nothing_is_left_to_lock():
    assert resolve_roll((3, 3, 3), (5, 5), (5,)).busted
    assert resolve_roll((3,), (12,), (12,)).busted


def test_sub_multisets_are_distinct_and_non_empty():
    assert sub_multisets((4, 4, 9)) == [(9,), (4,), (4, 9), (4, 4), (4, 4, 9)]


def test_play_turn_follows_scripted_dice():
    # Roll 1: 4 4 9 -> lock the 4s. Roll 2: whites 4 9 2, black 9 -> the 9 is lost.
    rng = SequenceRng([[4, 4, 9], [4, 9, 2], [9]])
    result = play_turn(make_chaser_policy(stop_at=3), rng, keep_history=True)
    assert result.outcome == "score"
    assert (result.option.kind, result.option.box, result.points) == ("set", 4, 3)
    assert result.rolls == 2
    assert result.history[1]["eliminated"] == (9,)


def test_play_turn_busts_on_crow_wild():
    rng = SequenceRng([[1, 5, 9], [2, 6, 10, 3], [12]])
    result = play_turn(greedy_roller_policy, rng)
    assert (result.outcome, result.points, result.value) == ("bust", 0, 1.0)


def test_policy_must_lock_a_die_it_holds():
    with pytest.raises(ValueError):
        play_turn(lambda state: (11,), SequenceRng([[1, 5, 9]]))


def test_simulate_turns_is_reproducible_and_consistent():
    first = simulate_turns(cautious_policy, 300, seed=5)
    again = simulate_turns(cautious_policy, 300, seed=5)
    assert first["mean_points"] == again["mean_points"]
    total = first["bust_rate"] + first["no_score_rate"] + first["score_rate"]
    assert total == pytest.approx(1.0)
    assert first["mean_value"] == pytest.approx(
        first["mean_points"] + first["bust_rate"] + first["no_score_rate"] * 4 / 3
    )


def test_small_rules_change_the_wild_face():
    rules = TurnRules(sides=4, initial_dice=2, added_dice=1, max_rolls=3, min_pattern=2)
    card = Scorecard.fresh(rules)
    assert card.open_sets == frozenset({1, 2, 3})
    options = {(o.kind, o.box): o.size for o in scoring_options((1, 4), card, rules)}
    assert options[("set", 1)] == 2
    assert options[("run", 2)] == 2


def test_turn_state_lists_lock_choices():
    state = TurnState(1, (), (2, 2, 7), TurnValues(FRESH))
    assert len(state.lock_choices()) == 5
    assert state.stop_option() is None
