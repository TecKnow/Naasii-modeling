"""Contract tests for naasii.patterns."""

import math

import numpy as np

from naasii.dice import (
    SIDES,
)
from naasii.patterns import (
    best_wild_run_length,
    best_wild_score_distribution,
    best_wild_set_size,
    enumerate_position_choices,
    exact_any_face_match_probability,
    exact_any_run_probability,
    exact_any_set_probability,
    exact_any_wild_run_probability,
    exact_any_wild_set_probability,
    largest_run_length_distribution,
    largest_set_size_distribution,
    largest_wild_run_length_distribution,
    largest_wild_set_size_distribution,
    longest_run_length,
    particular_face_count_distribution,
)


def brute_force_largest_set_size_distribution(num_dice: int) -> np.ndarray:
    from itertools import product

    outcome_counts = np.zeros(num_dice + 1, dtype=np.int64)
    for outcome in product(range(1, SIDES + 1), repeat=num_dice):
        _, face_counts = np.unique(outcome, return_counts=True)
        outcome_counts[face_counts.max()] += 1
    return outcome_counts / SIDES**num_dice


def brute_force_any_face_match_probability(
    num_dice: int, set_size: int, match_mode: str
) -> float:
    from itertools import product

    hits = 0
    for outcome in product(range(1, SIDES + 1), repeat=num_dice):
        _, face_counts = np.unique(outcome, return_counts=True)
        if match_mode == "exactly":
            event_holds = np.any(face_counts == set_size)
        else:
            event_holds = face_counts.max() >= set_size
        hits += int(event_holds)
    return hits / SIDES**num_dice

def brute_force_largest_run_length_distribution(num_dice: int) -> np.ndarray:
    from itertools import product

    outcome_counts = np.zeros(num_dice + 1, dtype=np.int64)
    for outcome in product(range(1, SIDES + 1), repeat=num_dice):
        outcome_counts[longest_run_length(np.array(outcome, dtype=np.int64))] += 1
    return outcome_counts / SIDES**num_dice

def brute_force_any_run_probability(num_dice: int, min_length: int) -> float:
    from itertools import product

    hits = 0
    for outcome in product(range(1, SIDES + 1), repeat=num_dice):
        hits += int(
            longest_run_length(np.array(outcome, dtype=np.int64)) >= min_length
        )
    return hits / SIDES**num_dice

def brute_force_largest_wild_set_size_distribution(num_dice: int) -> np.ndarray:
    from itertools import product

    outcome_counts = np.zeros(num_dice + 1, dtype=np.int64)
    for outcome in product(range(1, SIDES + 1), repeat=num_dice):
        outcome_counts[best_wild_set_size(np.array(outcome, dtype=np.int64))] += 1
    return outcome_counts / SIDES**num_dice

def brute_force_largest_wild_run_length_distribution(num_dice: int) -> np.ndarray:
    from itertools import product

    outcome_counts = np.zeros(num_dice + 1, dtype=np.int64)
    for outcome in product(range(1, SIDES + 1), repeat=num_dice):
        outcome_counts[best_wild_run_length(np.array(outcome, dtype=np.int64))] += 1
    return outcome_counts / SIDES**num_dice

def brute_force_best_wild_score_distribution(num_dice: int) -> np.ndarray:
    from itertools import product

    outcome_counts = np.zeros(num_dice + 1, dtype=np.int64)
    for outcome in product(range(1, SIDES + 1), repeat=num_dice):
        outcome_array = np.array(outcome, dtype=np.int64)
        outcome_counts[
            max(
                best_wild_set_size(outcome_array),
                best_wild_run_length(outcome_array),
            )
        ] += 1
    return outcome_counts / SIDES**num_dice


def test_particular_face_count_distribution_three_dice_known_values():
    count_values, probabilities = particular_face_count_distribution(num_dice=3)

    expected_probabilities = np.array([11**3, 3 * 11**2, 3 * 11, 1]) / SIDES**3
    assert np.array_equal(count_values, np.arange(4))
    assert np.allclose(probabilities, expected_probabilities)


def test_particular_face_count_distribution_probabilities_sum_to_one():
    count_values, probabilities = particular_face_count_distribution(num_dice=5)

    assert np.array_equal(count_values, np.arange(6))
    assert np.isclose(probabilities.sum(), 1.0)


def test_enumerate_position_choices_matches_comb_count():
    position_choices = enumerate_position_choices(5, 3)

    assert len(position_choices) == math.comb(5, 3)
    assert position_choices[0] == (1, 2, 3)
    assert position_choices[-1] == (3, 4, 5)


def test_enumerate_position_choices_edge_cases():
    assert enumerate_position_choices(4, 0) == ((),)
    assert enumerate_position_choices(4, 4) == ((1, 2, 3, 4),)


def test_enumerate_position_choices_rejects_invalid_k():
    for invalid_k in (-1, 5):
        try:
            enumerate_position_choices(4, invalid_k)
        except ValueError as exc:
            assert str(exc) == "choose_count must satisfy 0 <= choose_count <= num_dice"
        else:
            assert False, "Expected ValueError for invalid choose_count"


def test_longest_run_length_counts_consecutive_distinct_faces():
    assert longest_run_length(np.array([2, 3, 4, 9])) == 3


def test_longest_run_length_ignores_duplicates():
    assert longest_run_length(np.array([2, 2, 3, 4])) == 3


def test_longest_run_length_all_same_anchor():
    assert longest_run_length(np.array([8, 8, 8, 8])) == 1


def test_best_wild_set_size_uses_wilds_as_extra_copies():
    assert best_wild_set_size(np.array([5, 5, 12])) == 3


def test_best_wild_set_size_all_wilds_anchor():
    assert best_wild_set_size(np.array([12, 12, 12, 12])) == 4


def test_best_wild_run_length_fills_internal_gap():
    assert best_wild_run_length(np.array([4, 6, 12])) == 3


def test_best_wild_run_length_extends_endpoint():
    assert best_wild_run_length(np.array([4, 5, 12])) == 3


def test_best_wild_run_length_is_capped_at_eleven():
    assert best_wild_run_length(np.full(12, 12, dtype=np.int64)) == 11


def test_largest_wild_set_size_distribution_matches_bruteforce_three_dice():
    wild_set_sizes, probabilities = largest_wild_set_size_distribution(num_dice=3)

    assert np.array_equal(wild_set_sizes, np.array([1, 2, 3]))
    assert np.allclose(
        probabilities,
        brute_force_largest_wild_set_size_distribution(num_dice=3)[wild_set_sizes],
    )


def test_largest_wild_run_length_distribution_matches_bruteforce_three_dice():
    wild_run_lengths, probabilities = largest_wild_run_length_distribution(num_dice=3)

    assert np.array_equal(wild_run_lengths, np.array([1, 2, 3]))
    assert np.allclose(
        probabilities,
        brute_force_largest_wild_run_length_distribution(num_dice=3)[
            wild_run_lengths
        ],
    )


def test_best_wild_score_distribution_matches_bruteforce_four_dice():
    wild_best_scores, probabilities = best_wild_score_distribution(num_dice=4)

    assert np.array_equal(wild_best_scores, np.array([1, 2, 3, 4]))
    assert np.allclose(
        probabilities,
        brute_force_best_wild_score_distribution(num_dice=4)[wild_best_scores],
    )


def test_exact_any_wild_set_probability_matches_bruteforce():
    probability = exact_any_wild_set_probability(num_dice=4, min_size=3)

    assert np.isclose(
        probability,
        brute_force_largest_wild_set_size_distribution(num_dice=4)[3:].sum(),
    )


def test_exact_any_wild_run_probability_matches_bruteforce():
    probability = exact_any_wild_run_probability(num_dice=4, min_length=3)

    assert np.isclose(
        probability,
        brute_force_largest_wild_run_length_distribution(num_dice=4)[3:].sum(),
    )


def test_exact_any_wild_set_probability_zero_when_threshold_exceeds_num_dice():
    probability = exact_any_wild_set_probability(num_dice=4, min_size=5)

    assert probability == 0.0


def test_exact_any_wild_run_probability_zero_when_threshold_exceeds_cap():
    probability = exact_any_wild_run_probability(num_dice=4, min_length=5)

    assert probability == 0.0


def test_largest_run_length_distribution_matches_bruteforce_three_dice():
    run_lengths, probabilities = largest_run_length_distribution(num_dice=3)

    assert np.array_equal(run_lengths, np.array([1, 2, 3]))
    assert np.allclose(
        probabilities,
        brute_force_largest_run_length_distribution(num_dice=3)[run_lengths],
    )


def test_largest_run_length_distribution_matches_bruteforce_four_dice():
    run_lengths, probabilities = largest_run_length_distribution(num_dice=4)

    assert np.array_equal(run_lengths, np.array([1, 2, 3, 4]))
    assert np.allclose(
        probabilities,
        brute_force_largest_run_length_distribution(num_dice=4)[run_lengths],
    )


def test_largest_run_length_distribution_probabilities_sum_to_one():
    _, probabilities = largest_run_length_distribution(num_dice=5)

    assert np.isclose(probabilities.sum(), 1.0)


def test_exact_any_run_probability_three_dice_scoreable_anchor():
    probability = exact_any_run_probability(num_dice=3, min_length=3)

    assert np.isclose(probability, 10 * math.factorial(3) / SIDES**3)


def test_exact_any_run_probability_zero_when_threshold_exceeds_num_dice():
    probability = exact_any_run_probability(num_dice=4, min_length=5)

    assert probability == 0.0


def test_exact_any_run_probability_matches_bruteforce():
    probability = exact_any_run_probability(num_dice=4, min_length=3)

    assert np.isclose(probability, brute_force_any_run_probability(4, 3))


def test_largest_set_size_distribution_matches_bruteforce_three_dice():
    largest_sizes, probabilities = largest_set_size_distribution(num_dice=3)

    assert np.array_equal(largest_sizes, np.array([1, 2, 3]))
    assert np.allclose(
        probabilities,
        brute_force_largest_set_size_distribution(num_dice=3)[largest_sizes],
    )


def test_largest_set_size_distribution_matches_bruteforce_four_dice():
    largest_sizes, probabilities = largest_set_size_distribution(num_dice=4)

    assert np.array_equal(largest_sizes, np.array([1, 2, 3, 4]))
    assert np.allclose(
        probabilities,
        brute_force_largest_set_size_distribution(num_dice=4)[largest_sizes],
    )


def test_largest_set_size_distribution_all_same_anchor():
    largest_sizes, probabilities = largest_set_size_distribution(num_dice=5)

    assert largest_sizes[-1] == 5
    assert np.isclose(probabilities[-1], 1 / SIDES**4)


def test_exact_any_set_probability_three_dice_scoreable_anchor():
    probability = exact_any_set_probability(num_dice=3, min_size=3)

    assert np.isclose(probability, 1 / SIDES**2)


def test_exact_any_set_probability_zero_when_threshold_exceeds_num_dice():
    probability = exact_any_set_probability(num_dice=4, min_size=5)

    assert probability == 0.0


def test_exact_any_face_match_probability_exactly_matches_bruteforce():
    probability = exact_any_face_match_probability(
        num_dice=4, set_size=2, match_mode="exactly"
    )

    assert np.isclose(
        probability,
        brute_force_any_face_match_probability(4, 2, "exactly"),
    )


def test_exact_any_face_match_probability_at_least_matches_any_set_probability():
    probability = exact_any_face_match_probability(
        num_dice=6, set_size=3, match_mode="at_least"
    )

    assert np.isclose(probability, exact_any_set_probability(6, min_size=3))
