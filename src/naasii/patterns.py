"""Exact and simulated helpers for sets, runs, and wild 12s."""

import math

import numpy as np

from naasii.dice import (
    SIDES,
)


def particular_face_count_distribution(
    num_dice: int, sides: int = SIDES
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the exact distribution for how often one chosen face appears."""
    if num_dice < 0:
        raise ValueError("num_dice must be nonnegative")
    if sides <= 0:
        raise ValueError("sides must be positive")

    count_values = np.arange(num_dice + 1, dtype=np.int64)
    if sides == 1:
        probabilities = np.zeros(num_dice + 1, dtype=float)
        probabilities[-1] = 1.0
        return count_values, probabilities

    total_outcomes = sides**num_dice
    probabilities = np.array(
        [
            math.comb(num_dice, int(count))
            * (sides - 1) ** (num_dice - int(count))
            / total_outcomes
            for count in count_values
        ],
        dtype=float,
    )
    return count_values, probabilities


def enumerate_position_choices(
    num_dice: int, choose_count: int
) -> tuple[tuple[int, ...], ...]:
    """List the die-position choices counted by n choose k."""
    if num_dice < 0:
        raise ValueError("num_dice must be nonnegative")
    if choose_count < 0 or choose_count > num_dice:
        raise ValueError("choose_count must satisfy 0 <= choose_count <= num_dice")

    from itertools import combinations

    return tuple(combinations(range(1, num_dice + 1), choose_count))


def iterate_face_count_vectors(num_dice: int, sides: int = SIDES):
    """Yield labeled face-count vectors whose entries sum to num_dice."""
    if num_dice < 0:
        raise ValueError("num_dice must be nonnegative")
    if sides <= 0:
        raise ValueError("sides must be positive")

    current = [0] * sides

    def _recurse(face_index: int, remaining: int):
        if face_index == sides - 1:
            current[face_index] = remaining
            yield tuple(current)
            return

        for face_count in range(remaining + 1):
            current[face_index] = face_count
            yield from _recurse(face_index + 1, remaining - face_count)

    yield from _recurse(0, num_dice)


def largest_set_size_distribution(
    num_dice: int, sides: int = SIDES
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the exact distribution of the largest multiplicity on a roll."""
    if num_dice < 0:
        raise ValueError("num_dice must be nonnegative")
    if sides <= 0:
        raise ValueError("sides must be positive")
    if num_dice == 0:
        return np.array([0], dtype=np.int64), np.array([1.0])

    factorials = [math.factorial(i) for i in range(num_dice + 1)]
    total_permutations = factorials[num_dice]
    largest_size_outcome_counts = np.zeros(num_dice + 1, dtype=np.int64)

    for count_vector in iterate_face_count_vectors(num_dice, sides):
        outcome_count = total_permutations
        for count in count_vector:
            outcome_count //= factorials[count]
        largest_size_outcome_counts[max(count_vector)] += outcome_count

    largest_sizes = np.arange(1, num_dice + 1, dtype=np.int64)
    probabilities = largest_size_outcome_counts[largest_sizes] / (sides**num_dice)
    return largest_sizes, probabilities


def exact_any_set_probability(
    num_dice: int, min_size: int = 3, sides: int = SIDES
) -> float:
    """Compute the probability that some face appears at least min_size times."""
    if min_size <= 0:
        return 1.0

    largest_sizes, largest_probabilities = largest_set_size_distribution(
        num_dice, sides=sides
    )
    return float(largest_probabilities[largest_sizes >= min_size].sum())


def exact_any_face_match_probability(
    num_dice: int,
    set_size: int,
    match_mode: str = "at_least",
    sides: int = SIDES,
) -> float:
    """Compute the probability that some face matches the selected multiplicity event."""
    if num_dice < 0:
        raise ValueError("num_dice must be nonnegative")
    if sides <= 0:
        raise ValueError("sides must be positive")
    if match_mode not in {"at_least", "exactly"}:
        raise ValueError("match_mode must be 'at_least' or 'exactly'")
    if set_size <= 0:
        return 1.0
    if set_size > num_dice:
        return 0.0

    factorials = [math.factorial(i) for i in range(num_dice + 1)]
    total_permutations = factorials[num_dice]
    favorable_outcomes = 0

    for count_vector in iterate_face_count_vectors(num_dice, sides):
        if match_mode == "exactly":
            event_holds = set_size in count_vector
        else:
            event_holds = max(count_vector) >= set_size

        if not event_holds:
            continue

        outcome_count = total_permutations
        for count in count_vector:
            outcome_count //= factorials[count]
        favorable_outcomes += outcome_count

    return float(favorable_outcomes / (sides**num_dice))


def longest_run_length(roll: np.ndarray) -> int:
    """Return the largest number of consecutive distinct faces in a roll."""
    roll_values = np.asarray(roll, dtype=np.int64)
    if roll_values.ndim != 1:
        raise ValueError("roll must be one-dimensional")
    if roll_values.size == 0:
        return 0

    distinct_faces = np.unique(roll_values)
    longest_length = 1
    current_length = 1

    for previous_face, current_face in zip(distinct_faces[:-1], distinct_faces[1:]):
        if current_face == previous_face + 1:
            current_length += 1
            longest_length = max(longest_length, current_length)
        else:
            current_length = 1

    return int(longest_length)


def longest_true_streak(values: np.ndarray) -> int:
    """Return the largest number of consecutive True values."""
    truth_values = np.asarray(values, dtype=bool)
    if truth_values.ndim != 1:
        raise ValueError("values must be one-dimensional")
    if truth_values.size == 0:
        return 0

    longest_length = 0
    current_length = 0

    for is_present in truth_values:
        if is_present:
            current_length += 1
            longest_length = max(longest_length, current_length)
        else:
            current_length = 0

    return int(longest_length)


def largest_run_length_outcome_counts(num_dice: int, sides: int = SIDES) -> np.ndarray:
    """Count ordered outcomes by the largest run length present."""
    if num_dice < 0:
        raise ValueError("num_dice must be nonnegative")
    if sides <= 0:
        raise ValueError("sides must be positive")
    if num_dice == 0:
        return np.array([1], dtype=np.int64)

    factorials = [math.factorial(i) for i in range(num_dice + 1)]
    total_permutations = factorials[num_dice]
    longest_run_outcome_counts = np.zeros(num_dice + 1, dtype=np.int64)

    for count_vector in iterate_face_count_vectors(num_dice, sides):
        outcome_count = total_permutations
        for count in count_vector:
            outcome_count //= factorials[count]
        longest_run_outcome_counts[
            longest_true_streak(np.array(count_vector, dtype=np.int64) > 0)
        ] += outcome_count

    return longest_run_outcome_counts


def largest_run_length_distribution(
    num_dice: int, sides: int = SIDES
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the exact distribution of the largest run length on a roll."""
    outcome_counts = largest_run_length_outcome_counts(num_dice, sides=sides)
    if num_dice == 0:
        return np.array([0], dtype=np.int64), np.array([1.0])

    run_lengths = np.arange(1, num_dice + 1, dtype=np.int64)
    probabilities = outcome_counts[run_lengths] / (sides**num_dice)
    return run_lengths, probabilities


def exact_any_run_probability(
    num_dice: int, min_length: int = 3, sides: int = SIDES
) -> float:
    """Compute the probability that some run has length at least min_length."""
    if min_length <= 0:
        return 1.0
    if min_length > num_dice:
        return 0.0

    run_lengths, run_probabilities = largest_run_length_distribution(
        num_dice, sides=sides
    )
    return float(run_probabilities[run_lengths >= min_length].sum())


def best_wild_set_size_from_counts(face_counts: np.ndarray) -> int:
    """Return the largest set size attainable when 12 is wild."""
    face_count_values = np.asarray(face_counts, dtype=np.int64)
    if face_count_values.ndim != 1:
        raise ValueError("face_counts must be one-dimensional")
    if face_count_values.size == 0:
        return 0

    wild_count = int(face_count_values[-1])
    if face_count_values.size == 1:
        return wild_count

    return int(face_count_values[:-1].max() + wild_count)


def best_wild_set_size(roll: np.ndarray, sides: int = SIDES) -> int:
    """Return the largest set size attainable on a roll when 12 is wild."""
    roll_values = np.asarray(roll, dtype=np.int64)
    if roll_values.ndim != 1:
        raise ValueError("roll must be one-dimensional")

    face_counts = np.bincount(roll_values, minlength=sides + 1)[1:]
    return best_wild_set_size_from_counts(face_counts)


def best_wild_run_length_from_presence(
    non_twelve_presence: np.ndarray,
    wild_count: int,
) -> int:
    """Return the largest run length attainable from present values plus wild fillers."""
    presence_values = np.asarray(non_twelve_presence, dtype=bool)
    if presence_values.ndim != 1:
        raise ValueError("non_twelve_presence must be one-dimensional")
    if wild_count < 0:
        raise ValueError("wild_count must be nonnegative")
    if presence_values.size == 0:
        return 0

    best_length = 0
    window_start = 0
    missing_values = 0

    for window_end, has_value in enumerate(presence_values):
        if not has_value:
            missing_values += 1

        while missing_values > wild_count:
            if not presence_values[window_start]:
                missing_values -= 1
            window_start += 1

        best_length = max(best_length, window_end - window_start + 1)

    return int(min(best_length, presence_values.size))


def best_wild_run_length_from_counts(face_counts: np.ndarray) -> int:
    """Return the largest run length attainable when 12 is wild."""
    face_count_values = np.asarray(face_counts, dtype=np.int64)
    if face_count_values.ndim != 1:
        raise ValueError("face_counts must be one-dimensional")
    if face_count_values.size == 0:
        return 0

    return best_wild_run_length_from_presence(
        face_count_values[:-1] > 0,
        int(face_count_values[-1]),
    )


def best_wild_run_length(roll: np.ndarray, sides: int = SIDES) -> int:
    """Return the largest run length attainable on a roll when 12 is wild."""
    roll_values = np.asarray(roll, dtype=np.int64)
    if roll_values.ndim != 1:
        raise ValueError("roll must be one-dimensional")

    face_counts = np.bincount(roll_values, minlength=sides + 1)[1:]
    return best_wild_run_length_from_counts(face_counts)


def wild_pattern_summary_counts(
    num_dice: int,
    sides: int = SIDES,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Count attainable wild-set, wild-run, and best-score outcomes by size."""
    if num_dice < 0:
        raise ValueError("num_dice must be nonnegative")
    if sides <= 1:
        raise ValueError("sides must be at least 2")
    if num_dice == 0:
        return (
            np.array([1], dtype=np.int64),
            np.array([1], dtype=np.int64),
            np.array([1], dtype=np.int64),
            np.array([0, 0, 1], dtype=np.int64),
        )

    factorials = [math.factorial(i) for i in range(num_dice + 1)]
    total_permutations = factorials[num_dice]
    wild_set_outcome_counts = np.zeros(num_dice + 1, dtype=np.int64)
    wild_run_outcome_counts = np.zeros(num_dice + 1, dtype=np.int64)
    wild_best_outcome_counts = np.zeros(num_dice + 1, dtype=np.int64)
    wild_pattern_compare_counts = np.zeros(3, dtype=np.int64)

    for count_vector in iterate_face_count_vectors(num_dice, sides):
        outcome_count = total_permutations
        for count in count_vector:
            outcome_count //= factorials[count]

        wild_set_size = count_vector[-1] + max(count_vector[:-1])
        wild_run_length = best_wild_run_length_from_presence(
            np.array([count > 0 for count in count_vector[:-1]], dtype=bool),
            int(count_vector[-1]),
        )
        wild_best_score = max(wild_set_size, wild_run_length)

        wild_set_outcome_counts[wild_set_size] += outcome_count
        wild_run_outcome_counts[wild_run_length] += outcome_count
        wild_best_outcome_counts[wild_best_score] += outcome_count
        if wild_set_size > wild_run_length:
            wild_pattern_compare_counts[0] += outcome_count
        elif wild_run_length > wild_set_size:
            wild_pattern_compare_counts[1] += outcome_count
        else:
            wild_pattern_compare_counts[2] += outcome_count

    return (
        wild_set_outcome_counts,
        wild_run_outcome_counts,
        wild_best_outcome_counts,
        wild_pattern_compare_counts,
    )


def largest_wild_set_size_distribution(
    num_dice: int,
    sides: int = SIDES,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the exact distribution of the largest attainable set with wild 12s."""
    wild_set_outcome_counts, _, _, _ = wild_pattern_summary_counts(num_dice, sides=sides)
    if num_dice == 0:
        return np.array([0], dtype=np.int64), np.array([1.0])

    wild_set_sizes = np.arange(1, num_dice + 1, dtype=np.int64)
    wild_set_probabilities = wild_set_outcome_counts[wild_set_sizes] / (sides**num_dice)
    return wild_set_sizes, wild_set_probabilities


def exact_any_wild_set_probability(
    num_dice: int,
    min_size: int = 3,
    sides: int = SIDES,
) -> float:
    """Compute the probability that a wild-12 roll can make some set of at least min_size."""
    if min_size <= 0:
        return 1.0
    if min_size > num_dice:
        return 0.0

    wild_set_sizes, wild_set_probabilities = largest_wild_set_size_distribution(
        num_dice, sides=sides
    )
    return float(wild_set_probabilities[wild_set_sizes >= min_size].sum())


def largest_wild_run_length_distribution(
    num_dice: int,
    sides: int = SIDES,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the exact distribution of the largest attainable run with wild 12s."""
    _, wild_run_outcome_counts, _, _ = wild_pattern_summary_counts(num_dice, sides=sides)
    if num_dice == 0:
        return np.array([0], dtype=np.int64), np.array([1.0])

    wild_run_lengths = np.arange(
        1,
        min(num_dice, sides - 1) + 1,
        dtype=np.int64,
    )
    wild_run_probabilities = wild_run_outcome_counts[wild_run_lengths] / (sides**num_dice)
    return wild_run_lengths, wild_run_probabilities


def exact_any_wild_run_probability(
    num_dice: int,
    min_length: int = 3,
    sides: int = SIDES,
) -> float:
    """Compute the probability that a wild-12 roll can make some run of at least min_length."""
    if min_length <= 0:
        return 1.0
    if min_length > min(num_dice, sides - 1):
        return 0.0

    wild_run_lengths, wild_run_probabilities = largest_wild_run_length_distribution(
        num_dice, sides=sides
    )
    return float(wild_run_probabilities[wild_run_lengths >= min_length].sum())


def best_wild_score_distribution(
    num_dice: int,
    sides: int = SIDES,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the exact distribution of the best available score on a wild-12 roll."""
    _, _, wild_best_outcome_counts, _ = wild_pattern_summary_counts(num_dice, sides=sides)
    if num_dice == 0:
        return np.array([0], dtype=np.int64), np.array([1.0])

    wild_best_scores = np.arange(1, num_dice + 1, dtype=np.int64)
    wild_best_probabilities = wild_best_outcome_counts[wild_best_scores] / (sides**num_dice)
    return wild_best_scores, wild_best_probabilities


def best_wild_set_target_face(roll: np.ndarray, sides: int = SIDES) -> int:
    """Return the non-12 face that gives the strongest wild-assisted set."""
    roll_values = np.asarray(roll, dtype=np.int64)
    if roll_values.ndim != 1:
        raise ValueError("roll must be one-dimensional")

    face_counts = np.bincount(roll_values, minlength=sides + 1)[1:]
    target_scores = face_counts[:-1] + face_counts[-1]
    return int(np.flatnonzero(target_scores == target_scores.max())[0] + 1)


def best_wild_run_interval(
    dice_values: np.ndarray,
    locked_mask: np.ndarray | None = None,
    sides: int = SIDES,
) -> tuple[int, int, int, int, int]:
    """Return the preferred run interval for the current roll."""
    values = np.asarray(dice_values, dtype=np.int64)
    if values.ndim != 1:
        raise ValueError("dice_values must be one-dimensional")

    if locked_mask is None:
        locked_values = np.zeros(values.shape, dtype=bool)
    else:
        locked_values = np.asarray(locked_mask, dtype=bool)
        if locked_values.shape != values.shape:
            raise ValueError("locked_mask must match dice_values")

    face_counts = np.bincount(values, minlength=sides + 1)[1:]
    presence = face_counts[:-1] > 0
    wild_count = int(face_counts[-1])
    best_interval = (1, 0, 0, 0, 0)

    for start_index in range(presence.size):
        distinct_present_count = 0
        for end_index in range(start_index, presence.size):
            distinct_present_count += int(presence[end_index])
            interval_length = end_index - start_index + 1
            missing_count = interval_length - distinct_present_count
            if missing_count > wild_count:
                break

            unlocked_literal_count = int(
                (
                    (~locked_values)
                    & (values != sides)
                    & (values >= start_index + 1)
                    & (values <= end_index + 1)
                ).sum()
            )
            candidate_interval = (
                start_index + 1,
                end_index + 1,
                interval_length,
                distinct_present_count,
                unlocked_literal_count,
            )
            if (
                interval_length > best_interval[2]
                or (
                    interval_length == best_interval[2]
                    and distinct_present_count > best_interval[3]
                )
                or (
                    interval_length == best_interval[2]
                    and distinct_present_count == best_interval[3]
                    and unlocked_literal_count > best_interval[4]
                )
                or (
                    interval_length == best_interval[2]
                    and distinct_present_count == best_interval[3]
                    and unlocked_literal_count == best_interval[4]
                    and start_index + 1 < best_interval[0]
                )
            ):
                best_interval = candidate_interval

    return best_interval
