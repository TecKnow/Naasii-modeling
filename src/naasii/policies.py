"""Lock-and-reroll policies and the turn simulator that compares them."""

import numpy as np

from naasii.dice import (
    ADDED_DICE_PER_ROLL,
    INITIAL_DICE,
    MAX_ROLLS,
    MAX_TURN_DICE,
    SIDES,
)
from naasii.patterns import (
    best_wild_run_interval,
    best_wild_run_length,
    best_wild_set_size,
    best_wild_set_target_face,
)


def choose_set_policy_action(
    dice_values: np.ndarray,
    locked_mask: np.ndarray,
    sides: int = SIDES,
) -> dict:
    """Choose the next action for the set-chasing policy."""
    values = np.asarray(dice_values, dtype=np.int64)
    locked_values = np.asarray(locked_mask, dtype=bool)
    if values.ndim != 1:
        raise ValueError("dice_values must be one-dimensional")
    if locked_values.shape != values.shape:
        raise ValueError("locked_mask must match dice_values")

    best_set_size = best_wild_set_size(values, sides=sides)
    best_run_length = best_wild_run_length(values, sides=sides)
    target_face = best_wild_set_target_face(values, sides=sides)
    empty_new_locks = np.zeros(values.shape, dtype=bool)
    if best_set_size >= 3:
        return {
            "decision": "stop",
            "score_kind": "set",
            "score": int(best_set_size),
            "best_set_size": int(best_set_size),
            "best_run_length": int(best_run_length),
            "target_face": target_face,
            "target_interval": None,
            "new_locks_mask": empty_new_locks,
            "lock_count": 0,
            "description": f"Stop and score a {best_set_size}-set of {target_face}s",
        }

    unlocked_mask = ~locked_values
    new_locks_mask = unlocked_mask & ((values == target_face) | (values == sides))
    description = f"Lock {target_face}s and any 12s"
    if not new_locks_mask.any():
        unlocked_non_twelve_values = values[unlocked_mask & (values != sides)]
        if unlocked_non_twelve_values.size > 0:
            unlocked_face_counts = np.bincount(
                unlocked_non_twelve_values, minlength=sides + 1
            )[1:sides]
            fallback_face = int(
                np.flatnonzero(unlocked_face_counts == unlocked_face_counts.max())[0] + 1
            )
            new_locks_mask = unlocked_mask & (values == fallback_face)
            description = f"No new {target_face}s appeared, so lock the remaining {fallback_face}s"
        else:
            new_locks_mask = unlocked_mask & (values == sides)
            description = "Only wild 12s remain unlocked, so lock them"

    if not new_locks_mask.any():
        raise ValueError("set policy must lock at least one die when continuing")

    return {
        "decision": "continue",
        "score_kind": "none",
        "score": 0,
        "best_set_size": int(best_set_size),
        "best_run_length": int(best_run_length),
        "target_face": target_face,
        "target_interval": None,
        "new_locks_mask": new_locks_mask,
        "lock_count": int(new_locks_mask.sum()),
        "description": description,
    }


def choose_run_policy_action(
    dice_values: np.ndarray,
    locked_mask: np.ndarray,
    sides: int = SIDES,
) -> dict:
    """Choose the next action for the run-chasing policy."""
    values = np.asarray(dice_values, dtype=np.int64)
    locked_values = np.asarray(locked_mask, dtype=bool)
    if values.ndim != 1:
        raise ValueError("dice_values must be one-dimensional")
    if locked_values.shape != values.shape:
        raise ValueError("locked_mask must match dice_values")

    best_set_size = best_wild_set_size(values, sides=sides)
    interval_start, interval_end, best_run_length, _, _ = best_wild_run_interval(
        values,
        locked_values,
        sides=sides,
    )
    empty_new_locks = np.zeros(values.shape, dtype=bool)
    if best_run_length >= 3:
        return {
            "decision": "stop",
            "score_kind": "run",
            "score": int(best_run_length),
            "best_set_size": int(best_set_size),
            "best_run_length": int(best_run_length),
            "target_face": None,
            "target_interval": (interval_start, interval_end),
            "new_locks_mask": empty_new_locks,
            "lock_count": 0,
            "description": (
                f"Stop and score a {best_run_length}-run from {interval_start} to {interval_end}"
            ),
        }

    unlocked_mask = ~locked_values
    new_locks_mask = unlocked_mask & (
        ((values != sides) & (values >= interval_start) & (values <= interval_end))
        | (values == sides)
    )
    if interval_start == interval_end:
        description = f"Lock {interval_start}s and any 12s"
    else:
        description = f"Lock dice already in {interval_start}-{interval_end} and any 12s"

    if not new_locks_mask.any():
        unlocked_non_twelve_values = values[unlocked_mask & (values != sides)]
        if unlocked_non_twelve_values.size > 0:
            fallback_face = int(unlocked_non_twelve_values.min())
            new_locks_mask = unlocked_mask & (values == fallback_face)
            description = (
                f"The best interval is already locked, so lock the lowest remaining face {fallback_face}"
            )
        else:
            new_locks_mask = unlocked_mask & (values == sides)
            description = "Only wild 12s remain unlocked, so lock them"

    if not new_locks_mask.any():
        raise ValueError("run policy must lock at least one die when continuing")

    return {
        "decision": "continue",
        "score_kind": "none",
        "score": 0,
        "best_set_size": int(best_set_size),
        "best_run_length": int(best_run_length),
        "target_face": None,
        "target_interval": (interval_start, interval_end),
        "new_locks_mask": new_locks_mask,
        "lock_count": int(new_locks_mask.sum()),
        "description": description,
    }


def choose_greedy_policy_action(
    dice_values: np.ndarray,
    locked_mask: np.ndarray,
    sides: int = SIDES,
) -> dict:
    """Choose the next action for the greedy-best policy."""
    values = np.asarray(dice_values, dtype=np.int64)
    locked_values = np.asarray(locked_mask, dtype=bool)
    if values.ndim != 1:
        raise ValueError("dice_values must be one-dimensional")
    if locked_values.shape != values.shape:
        raise ValueError("locked_mask must match dice_values")

    set_action = choose_set_policy_action(values, locked_values, sides=sides)
    run_action = choose_run_policy_action(values, locked_values, sides=sides)
    best_set_size = int(set_action["best_set_size"])
    best_run_length = int(run_action["best_run_length"])

    if best_set_size >= 3 or best_run_length >= 3:
        if best_set_size > best_run_length:
            greedy_action = dict(set_action)
            greedy_action["description"] = (
                f"Greedy-best stops with the larger set: {set_action['description']}"
            )
            return greedy_action
        if best_run_length > best_set_size:
            greedy_action = dict(run_action)
            greedy_action["description"] = (
                f"Greedy-best stops with the larger run: {run_action['description']}"
            )
            return greedy_action

        greedy_action = dict(run_action)
        greedy_action["description"] = (
            f"Greedy-best sees a tie at {best_run_length} points and takes the run"
        )
        return greedy_action

    if best_set_size > best_run_length:
        greedy_action = dict(set_action)
        greedy_action["description"] = (
            f"Greedy-best follows the set plan: {set_action['description']}"
        )
        return greedy_action

    if best_run_length > best_set_size:
        greedy_action = dict(run_action)
        greedy_action["description"] = (
            f"Greedy-best follows the run plan: {run_action['description']}"
        )
        return greedy_action

    if int(set_action["lock_count"]) > int(run_action["lock_count"]):
        greedy_action = dict(set_action)
        greedy_action["description"] = (
            f"Greedy-best sees a tie in score size and keeps more dice for sets: {set_action['description']}"
        )
        return greedy_action

    greedy_action = dict(run_action)
    greedy_action["description"] = (
        f"Greedy-best breaks the tie toward runs: {run_action['description']}"
    )
    return greedy_action


def choose_policy_action(
    policy_name: str,
    dice_values: np.ndarray,
    locked_mask: np.ndarray,
    sides: int = SIDES,
) -> dict:
    """Dispatch to the action rule for one reroll policy."""
    if policy_name == "set-chasing":
        return choose_set_policy_action(dice_values, locked_mask, sides=sides)
    if policy_name == "run-chasing":
        return choose_run_policy_action(dice_values, locked_mask, sides=sides)
    if policy_name == "greedy-best":
        return choose_greedy_policy_action(dice_values, locked_mask, sides=sides)
    raise ValueError(f"Unknown policy_name: {policy_name}")


def simulate_turn(
    policy_name: str,
    rng: np.random.Generator | None = None,
    max_rolls: int = MAX_ROLLS,
    sides: int = SIDES,
) -> dict:
    """Simulate one Naasii turn under a simple locking policy."""
    if max_rolls <= 0:
        raise ValueError("max_rolls must be positive")

    turn_rng = np.random.default_rng() if rng is None else rng
    current_values = turn_rng.integers(1, sides + 1, size=INITIAL_DICE, dtype=np.int64)
    locked_mask = np.zeros(INITIAL_DICE, dtype=bool)
    turn_history = []

    for roll_number in range(1, max_rolls + 1):
        if roll_number > 1:
            rerolled_mask = ~locked_mask
            current_values = current_values.copy()
            if rerolled_mask.any():
                current_values[rerolled_mask] = turn_rng.integers(
                    1,
                    sides + 1,
                    size=int(rerolled_mask.sum()),
                    dtype=np.int64,
                )
            new_values = turn_rng.integers(
                1,
                sides + 1,
                size=ADDED_DICE_PER_ROLL,
                dtype=np.int64,
            )
            current_values = np.concatenate([current_values, new_values])
            locked_mask = np.concatenate(
                [locked_mask, np.zeros(ADDED_DICE_PER_ROLL, dtype=bool)]
            )

        action = choose_policy_action(policy_name, current_values, locked_mask, sides=sides)
        locked_before_mask = locked_mask.copy()
        turn_step = {
            "roll_number": roll_number,
            "values": current_values.copy(),
            "locked_before_mask": locked_before_mask,
            "best_set_size": int(action["best_set_size"]),
            "best_run_length": int(action["best_run_length"]),
            "decision": action["decision"],
            "score_kind": action["score_kind"],
            "score": int(action["score"]),
            "target_face": action["target_face"],
            "target_interval": action["target_interval"],
        }

        if action["decision"] == "stop":
            turn_step["locked_after_mask"] = locked_before_mask.copy()
            turn_step["rerolled_next_mask"] = np.zeros_like(locked_before_mask)
            turn_step["decision_description"] = action["description"]
            turn_history.append(turn_step)
            return {
                "policy_name": policy_name,
                "history": tuple(turn_history),
                "final_score": int(action["score"]),
                "stop_roll": roll_number,
                "score_kind": action["score_kind"],
            }

        if roll_number == max_rolls:
            turn_step["decision"] = "no-score"
            turn_step["score_kind"] = "none"
            turn_step["score"] = 0
            turn_step["locked_after_mask"] = locked_before_mask.copy()
            turn_step["rerolled_next_mask"] = np.zeros_like(locked_before_mask)
            turn_step["decision_description"] = (
                f"Roll {max_rolls} is the limit, so the turn ends at 0"
            )
            turn_history.append(turn_step)
            return {
                "policy_name": policy_name,
                "history": tuple(turn_history),
                "final_score": 0,
                "stop_roll": 0,
                "score_kind": "none",
            }

        new_locks_mask = np.asarray(action["new_locks_mask"], dtype=bool)
        if new_locks_mask.shape != locked_before_mask.shape:
            raise ValueError("new_locks_mask must match current dice_values")
        if not new_locks_mask.any():
            raise ValueError("continuing a turn requires locking at least one die")

        locked_after_mask = locked_before_mask | new_locks_mask
        turn_step["locked_after_mask"] = locked_after_mask.copy()
        turn_step["rerolled_next_mask"] = ~locked_after_mask
        turn_step["decision_description"] = action["description"]
        turn_history.append(turn_step)
        locked_mask = locked_after_mask

    raise AssertionError("simulate_turn should always return before the loop ends")


def simulate_policy_trials(
    policy_name: str,
    num_trials: int,
    rng_seed: int = 0,
    sides: int = SIDES,
) -> dict:
    """Simulate many turns under one reroll policy and summarize the outcomes."""
    if num_trials <= 0:
        raise ValueError("num_trials must be positive")

    trial_rng = np.random.default_rng(rng_seed)
    final_scores = np.zeros(num_trials, dtype=np.int64)
    stop_rolls = np.zeros(num_trials, dtype=np.int64)
    score_kind_codes = np.zeros(num_trials, dtype=np.int64)
    score_kind_code_map = {"none": 0, "set": 1, "run": 2}

    for trial_index in range(num_trials):
        turn_result = simulate_turn(policy_name, rng=trial_rng, sides=sides)
        final_scores[trial_index] = int(turn_result["final_score"])
        stop_rolls[trial_index] = int(turn_result["stop_roll"])
        score_kind_codes[trial_index] = score_kind_code_map[turn_result["score_kind"]]

    stop_probabilities = (
        np.bincount(stop_rolls, minlength=MAX_ROLLS + 1) / num_trials
    )
    final_score_probabilities = (
        np.bincount(final_scores, minlength=MAX_TURN_DICE + 1) / num_trials
    )
    cumulative_score_probabilities = np.array(
        [
            ((stop_rolls > 0) & (stop_rolls <= roll_number)).mean()
            for roll_number in range(1, MAX_ROLLS + 1)
        ],
        dtype=float,
    )
    score_kind_probabilities = (
        np.bincount(score_kind_codes, minlength=3) / num_trials
    )
    scoring_turn_mask = stop_rolls > 0
    average_stop_roll_when_scoring = (
        float(stop_rolls[scoring_turn_mask].mean())
        if scoring_turn_mask.any()
        else np.nan
    )

    return {
        "final_scores": final_scores,
        "stop_rolls": stop_rolls,
        "score_kind_probabilities": score_kind_probabilities,
        "stop_probabilities": stop_probabilities,
        "final_score_probabilities": final_score_probabilities,
        "cumulative_score_probabilities": cumulative_score_probabilities,
        "score_rate": float(scoring_turn_mask.mean()),
        "average_final_score": float(final_scores.mean()),
        "average_stop_roll_when_scoring": average_stop_roll_when_scoring,
        "scoreless_turn_rate": float((final_scores == 0).mean()),
    }


def sample_policy_histories(
    policy_name: str,
    sample_count: int,
    rng_seed: int = 0,
    sides: int = SIDES,
) -> tuple[dict, ...]:
    """Return a small fixed bank of sample turns for one policy."""
    if sample_count < 0:
        raise ValueError("sample_count must be nonnegative")

    sample_rng = np.random.default_rng(rng_seed)
    return tuple(
        simulate_turn(policy_name, rng=sample_rng, sides=sides)
        for _ in range(sample_count)
    )
