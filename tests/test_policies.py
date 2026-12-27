"""Contract tests for naasii.policies."""

import numpy as np

from naasii.policies import (
    choose_greedy_policy_action,
    choose_run_policy_action,
    choose_set_policy_action,
    simulate_policy_trials,
    simulate_turn,
)
from naasii.testing import (
    SequenceRng,
)


def test_choose_set_policy_action_stops_on_scoreable_set():
    action = choose_set_policy_action(
        np.array([5, 5, 12], dtype=np.int64),
        np.array([False, False, False]),
    )

    assert action["decision"] == "stop"
    assert action["score_kind"] == "set"
    assert action["score"] == 3


def test_choose_set_policy_action_locks_target_face_and_wilds():
    action = choose_set_policy_action(
        np.array([5, 8, 12], dtype=np.int64),
        np.array([False, False, False]),
    )

    assert action["decision"] == "continue"
    assert action["target_face"] == 5
    assert np.array_equal(
        action["new_locks_mask"],
        np.array([True, False, True]),
    )


def test_choose_set_policy_action_fallback_locks_new_face_when_target_is_locked():
    action = choose_set_policy_action(
        np.array([5, 5, 1, 7], dtype=np.int64),
        np.array([True, True, False, False]),
    )

    assert action["decision"] == "continue"
    assert np.array_equal(
        action["new_locks_mask"],
        np.array([False, False, True, False]),
    )


def test_choose_run_policy_action_stops_on_scoreable_run():
    action = choose_run_policy_action(
        np.array([5, 7, 12], dtype=np.int64),
        np.array([False, False, False]),
    )

    assert action["decision"] == "stop"
    assert action["score_kind"] == "run"
    assert action["score"] == 3
    assert action["target_interval"] == (5, 7)


def test_choose_run_policy_action_locks_interval_faces():
    action = choose_run_policy_action(
        np.array([5, 6, 9], dtype=np.int64),
        np.array([False, False, False]),
    )

    assert action["decision"] == "continue"
    assert action["target_interval"] == (5, 6)
    assert np.array_equal(
        action["new_locks_mask"],
        np.array([True, True, False]),
    )


def test_choose_greedy_policy_action_breaks_continue_ties_with_more_locks():
    action = choose_greedy_policy_action(
        np.array([5, 5, 6], dtype=np.int64),
        np.array([False, False, False]),
    )

    assert action["decision"] == "continue"
    assert action["target_interval"] == (5, 6)
    assert np.array_equal(
        action["new_locks_mask"],
        np.array([True, True, True]),
    )


def test_simulate_turn_roll_sizes_and_locked_values_progress_correctly():
    sequence_rng = SequenceRng(
        [
            [2, 7, 12],
            [8],
            [9, 10],
            [9, 10],
            [4, 11],
            [6, 9, 10],
            [11, 7],
        ]
    )
    turn_result = simulate_turn("set-chasing", rng=sequence_rng)
    turn_history = turn_result["history"]

    assert [step["values"].size for step in turn_history] == [3, 5, 7, 9]
    assert [step["decision"] for step in turn_history] == [
        "continue",
        "continue",
        "continue",
        "no-score",
    ]
    assert [step["locked_after_mask"].sum() for step in turn_history[:-1]] == [2, 3, 4]
    assert np.array_equal(turn_history[0]["rerolled_next_mask"], np.array([False, True, False]))
    assert np.array_equal(turn_history[1]["values"][:3], np.array([2, 8, 12]))
    assert np.array_equal(turn_history[2]["values"][:3], np.array([2, 8, 12]))
    assert turn_result["final_score"] == 0
    assert turn_result["stop_roll"] == 0


def test_simulate_turn_locked_twelves_remain_wild_until_scoring():
    sequence_rng = SequenceRng(
        [
            [5, 9, 12],
            [5],
            [1, 2],
        ]
    )
    turn_result = simulate_turn("set-chasing", rng=sequence_rng)
    turn_history = turn_result["history"]

    assert np.array_equal(turn_history[0]["values"], np.array([5, 9, 12]))
    assert np.array_equal(turn_history[1]["values"][:3], np.array([5, 5, 12]))
    assert turn_result["final_score"] == 3
    assert turn_result["stop_roll"] == 2
    assert turn_result["score_kind"] == "set"


def test_simulate_policy_trials_reproducible_with_fixed_seed():
    results_a = simulate_policy_trials("greedy-best", num_trials=40, rng_seed=77)
    results_b = simulate_policy_trials("greedy-best", num_trials=40, rng_seed=77)

    assert np.array_equal(results_a["final_scores"], results_b["final_scores"])
    assert np.array_equal(results_a["stop_rolls"], results_b["stop_rolls"])
    assert np.allclose(
        results_a["cumulative_score_probabilities"],
        results_b["cumulative_score_probabilities"],
    )
