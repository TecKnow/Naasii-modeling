"""Exact summaries built on the rules engine and solver, for the notebooks.

Each function answers one question a notebook asks, and returns plain numbers
or small arrays that are easy to plot.
"""

from __future__ import annotations

import math
from collections import Counter

import numpy as np

from naasii.game import (
    STANDARD_RULES,
    Dice,
    Scorecard,
    TurnRules,
    TurnState,
    TurnValues,
    play_turn,
    sorted_dice,
)
from naasii.solver import (
    TurnSolution,
    _surjections,
    dice_space,
    stop_table,
    survivor_coefficients,
)


def parse_dice(text: str, rules: TurnRules = STANDARD_RULES) -> Dice:
    """Read dice typed as numbers separated by spaces or commas, e.g. ``"3 3 7 12"``."""
    words = text.replace(",", " ").split()
    dice = []
    for word in words:
        if not word.isdigit() or not 1 <= int(word) <= rules.sides:
            raise ValueError(
                f"'{word}' is not a die face. Use whole numbers from 1 to {rules.sides}."
            )
        dice.append(int(word))
    return sorted_dice(dice)


def format_dice(dice) -> str:
    return " ".join(str(die) for die in dice) if len(dice) else "none"


def roll_score_distribution(
    num_dice: int,
    scorecard: Scorecard | None = None,
    rules: TurnRules = STANDARD_RULES,
) -> np.ndarray:
    """Chance that one roll of ``num_dice`` white dice has each best legal score.

    Entry ``p`` of the result is the probability that the best legal score is
    exactly ``p`` points; entry 0 is the chance that nothing can be scored.
    """
    scorecard = scorecard if scorecard is not None else Scorecard.fresh(rules)
    space = dice_space(rules.sides, rules.max_white(rules.max_rolls))
    table = stop_table(space, TurnValues(scorecard), rules)
    rows = np.arange(space.offset[num_dice], space.offset[num_dice + 1])
    chance = space.arrangements[rows] / rules.sides**num_dice
    return np.bincount(table.points[rows], weights=chance, minlength=num_dice + 1)


def box_reach_chances(
    num_dice: int, rules: TurnRules = STANDARD_RULES
) -> tuple[np.ndarray, np.ndarray]:
    """Chance that one roll of ``num_dice`` dice could cross each Set box and each Run box."""
    space = dice_space(rules.sides, rules.max_white(rules.max_rolls))
    rows = np.arange(space.offset[num_dice], space.offset[num_dice + 1])
    chance = space.arrangements[rows] / rules.sides**num_dice
    set_chance, run_chance = [], []
    for face in rules.faces:
        only_set = stop_table(space, TurnValues(Scorecard.from_open([face], [])), rules)
        only_run = stop_table(space, TurnValues(Scorecard.from_open([], [face])), rules)
        set_chance.append(float(chance[np.isfinite(only_set.worth[rows])].sum()))
        run_chance.append(float(chance[np.isfinite(only_run.worth[rows])].sum()))
    return np.array(set_chance), np.array(run_chance)


def crow_wild_chance(crows: int, rules: TurnRules = STANDARD_RULES) -> float:
    """Chance that at least one of ``crows`` black dice shows the wild face."""
    return 1.0 - (1.0 - 1.0 / rules.sides) ** crows


def die_elimination_chance(crows: int, rules: TurnRules = STANDARD_RULES) -> float:
    """Chance that one particular just-rolled white die is eliminated."""
    plain = (rules.sides - 1) / rules.sides
    return plain * (1.0 - (1.0 - 1.0 / rules.sides) ** crows)


def survivor_count_distribution(
    rolled: int, crows: int, rules: TurnRules = STANDARD_RULES
) -> np.ndarray:
    """Chance that exactly ``s`` of ``rolled`` white dice survive ``crows`` black dice.

    Black wilds eliminate nothing (they threaten a Bust instead), so each black
    die removes a number only when it shows a plain face.
    """
    sides = rules.sides
    result = np.zeros(rolled + 1)
    for plain_crows in range(crows + 1):
        weight = (
            math.comb(crows, plain_crows)
            * ((sides - 1) / sides) ** plain_crows
            * (1 / sides) ** (crows - plain_crows)
        )
        for faces in range(plain_crows + 1):
            if faces == 0 and plain_crows > 0:
                continue
            ways = math.comb(sides - 1, faces) * _surjections(plain_crows, faces)
            chance_faces = ways / (sides - 1) ** plain_crows
            lose = faces / sides
            for survivors in range(rolled + 1):
                result[survivors] += (
                    weight
                    * chance_faces
                    * math.comb(rolled, survivors)
                    * (1 - lose) ** survivors
                    * lose ** (rolled - survivors)
                )
    return result


def roll_fates(
    rolled: int, crows: int, locked_wilds: int = 0, rules: TurnRules = STANDARD_RULES
) -> dict[str, float]:
    """Chance of each fate for one roll: safe, Bust by Crow wild, or nothing left to lock."""
    sides = rules.sides
    space = dice_space(sides, rules.max_white(rules.max_rolls))
    rows = np.arange(space.cum[rolled])
    size = space.size[rows]
    wilds = space.wilds[rows]
    fates = {"safe": 0.0, "crow_wild": 0.0, "nothing_to_lock": 0.0}
    for black_wilds in range(crows + 1):
        weight = (
            math.comb(crows, black_wilds)
            * (1 / sides) ** black_wilds
            * (1 - 1 / sides) ** (crows - black_wilds)
        )
        coef = survivor_coefficients(rules, rolled, crows - black_wilds)
        chance = weight * space.arrangements[rows] * coef[size, space.distinct_plain[rows]]
        short = locked_wilds + wilds < black_wilds
        from_roll = np.maximum(black_wilds - locked_wilds, 0)
        emptied = ~short & (size - from_roll <= 0)
        fates["crow_wild"] += float(chance[short].sum())
        fates["nothing_to_lock"] += float(chance[emptied].sum())
        fates["safe"] += float(chance[~short & ~emptied].sum())
    return fates


def simulate_crow_roll(
    rolled: int,
    crows: int,
    trials: int,
    seed: int | None = None,
    rules: TurnRules = STANDARD_RULES,
) -> np.ndarray:
    """Simulate ``trials`` rolls and return how many white dice survived each one."""
    rng = np.random.default_rng(seed)
    white = rng.integers(1, rules.sides + 1, size=(trials, rolled))
    black = rng.integers(1, rules.sides + 1, size=(trials, max(crows, 1)))
    if crows == 0:
        return np.full(trials, rolled)
    hit = (white[:, :, None] == black[:, None, :]) & (white[:, :, None] != rules.wild)
    return rolled - hit.any(axis=2).sum(axis=1)


def last_roll_outcomes(
    solution: TurnSolution, locked, to_roll: int
) -> dict[str, np.ndarray | float]:
    """Exactly what the final roll can do from a given position.

    Returns the chance of a Bust, of ending with no score, and of each final
    number of points, plus the expected worth of rolling.
    """
    rules, space, values = solution.rules, solution.space, solution.values
    roll = rules.max_rolls
    crows = rules.black_dice(roll)
    sides = rules.sides
    locked_index = space.index(sorted_dice(locked))
    locked_wilds = int(space.wilds[locked_index])
    max_points = rules.max_white(roll)
    points = np.zeros(max_points + 1)
    bust = no_score = worth = 0.0
    for black_wilds in range(crows + 1):
        weight = (
            math.comb(crows, black_wilds)
            * (1 / sides) ** black_wilds
            * (1 - 1 / sides) ** (crows - black_wilds)
        )
        coef = survivor_coefficients(rules, to_roll, crows - black_wilds)
        for size in range(to_roll + 1):
            rows = np.arange(space.offset[size], space.offset[size + 1])
            chance = weight * space.arrangements[rows] * coef[size, space.distinct_plain[rows]]
            index = np.full(len(rows), locked_index, dtype=np.int64)
            for column in range(size):
                index = space.add[index, space.level_dice[size][:, column]]
            index = space.drop_wild[black_wilds][index]
            from_roll = max(black_wilds - locked_wilds, 0)
            busted = (index == space.n) | (size - from_roll <= 0)
            safe_index = np.where(busted, 0, index)
            stop_worth = solution.stop.worth[safe_index]
            scored = ~busted & np.isfinite(stop_worth)
            empty = ~busted & ~np.isfinite(stop_worth)
            bust += float(chance[busted].sum())
            no_score += float(chance[empty].sum())
            points += np.bincount(
                solution.stop.points[safe_index][scored],
                weights=chance[scored],
                minlength=max_points + 1,
            )
            worth += float((chance[scored] * stop_worth[scored]).sum())
    worth += bust * values.bust + no_score * values.no_score
    return {"bust": bust, "no_score": no_score, "points": points, "worth": worth}


def first_roll_shape(dice: Dice, rules: TurnRules = STANDARD_RULES) -> str:
    """A short plain-language description of a three-dice opening roll."""
    wilds = sum(1 for die in dice if die == rules.wild)
    plain = sorted(die for die in dice if die != rules.wild)
    if wilds >= 2:
        return "two or three 12s"
    if wilds == 1:
        gap = plain[1] - plain[0]
        if gap == 0:
            return "a 12 and a pair"
        return "a 12 and two neighbours" if gap <= 2 else "a 12 and two far apart"
    if plain[0] == plain[2]:
        return "three of a kind"
    if plain[0] == plain[1] or plain[1] == plain[2]:
        return "a pair and one other"
    gaps = (plain[1] - plain[0], plain[2] - plain[1])
    if gaps == (1, 1):
        return "three in a row"
    if min(gaps) <= 2:
        return "two close together, one apart"
    return "three scattered numbers"


def first_roll_table(solution: TurnSolution) -> list[dict]:
    """Best play for every possible opening roll, with its chance and worth."""
    rules, space = solution.rules, solution.space
    size = rules.initial_dice
    table = []
    for index in range(space.offset[size], space.offset[size + 1]):
        dice = space.dice(int(index))
        choices = solution.choices(1, (), dice)
        action, worth = choices[0]
        table.append(
            {
                "dice": dice,
                "chance": float(space.arrangements[index] / rules.sides**size),
                "shape": first_roll_shape(dice, rules),
                "action": action,
                "locks": 0 if action == "stop" else len(action),
                "worth": worth,
                "stop_worth": dict(choices).get("stop"),
            }
        )
    return table


def decision_log(
    solution: TurnSolution, trials: int, seed: int | None = None
) -> list[dict]:
    """Play ``trials`` turns with best play and record every decision made.

    Each record holds the roll number, the points that could be banked at that
    moment (0 if none), and whether best play stopped.
    """
    best_play = solution.policy()
    records: list[dict] = []

    def recording_policy(state: TurnState):
        action = best_play(state)
        stop = state.stop_option()
        records.append(
            {
                "roll": state.roll,
                "points": stop[0].size if stop else 0,
                "dice": len(state.all_dice),
                "stopped": action == "stop",
            }
        )
        return action

    rng = np.random.default_rng(seed)
    for _ in range(trials):
        play_turn(recording_policy, rng, solution.values, solution.rules)
    return records


def stop_rate_table(records: list[dict], rules: TurnRules = STANDARD_RULES):
    """Share of decisions where best play stopped, by roll and points in hand."""
    seen: Counter = Counter()
    stopped: Counter = Counter()
    for record in records:
        key = (record["roll"], record["points"])
        seen[key] += 1
        stopped[key] += record["stopped"]
    rolls = list(range(1, rules.max_rolls))
    points = list(range(rules.min_pattern, rules.max_white(rules.max_rolls - 1) + 1))
    rate = np.full((len(rolls), len(points)), np.nan)
    count = np.zeros((len(rolls), len(points)), dtype=int)
    for i, roll in enumerate(rolls):
        for j, point in enumerate(points):
            if seen[(roll, point)]:
                rate[i, j] = stopped[(roll, point)] / seen[(roll, point)]
                count[i, j] = seen[(roll, point)]
    return rolls, points, rate, count


def policy_chain(solution: TurnSolution) -> dict:
    """The Markov chain you get by always making the best choice.

    Every outcome of every roll is listed one at a time, so this is only
    practical for small versions of the game. The result holds the state
    labels, a group name for each state, and the transition matrix: entry
    ``[i, j]`` is the chance of moving from state ``i`` to state ``j`` in one
    step. Ending states (Bust, No score, Score) move only to themselves.
    """
    import itertools

    from naasii.game import best_option, resolve_roll

    rules, values = solution.rules, solution.values
    faces = range(1, rules.sides + 1)
    start = ("start",)
    order: list[tuple] = [start]
    seen = {start}
    moves: dict[tuple, dict[tuple, float]] = {}
    queue = [start]

    def roll_from(locked: Dice, to_roll: int, roll: int) -> dict[tuple, float]:
        crows = rules.black_dice(roll)
        targets: dict[tuple, float] = {}
        outcomes = list(itertools.product(faces, repeat=to_roll + crows))
        for outcome in outcomes:
            result = resolve_roll(locked, outcome[:to_roll], outcome[to_roll:], rules)
            target = ("bust",) if result.busted else ("decide", roll, result.locked, result.rolled)
            targets[target] = targets.get(target, 0.0) + 1.0 / len(outcomes)
        return targets

    while queue:
        state = queue.pop(0)
        if state[0] == "start":
            targets = roll_from((), rules.initial_dice, 1)
        elif state[0] == "decide":
            _, roll, locked, rolled = state
            action = solution.best_choice(roll, locked, rolled)[0]
            if action == "stop":
                option = best_option(sorted_dice(locked + rolled), values, rules)
                targets = {("score", option[0].size) if option else ("no_score",): 1.0}
            else:
                left = list(rolled)
                for die in action:
                    left.remove(die)
                targets = roll_from(
                    sorted_dice(locked + tuple(action)), len(left) + rules.added_dice, roll + 1
                )
        else:
            targets = {state: 1.0}
        moves[state] = targets
        for target in targets:
            if target not in seen:
                seen.add(target)
                order.append(target)
                queue.append(target)

    def rank(state: tuple) -> tuple:
        kinds = {"start": 0, "decide": 1, "bust": 2, "no_score": 3, "score": 4}
        return (kinds[state[0]],) + tuple(state[1:])

    order.sort(key=rank)
    position = {state: index for index, state in enumerate(order)}
    matrix = np.zeros((len(order), len(order)))
    for state, targets in moves.items():
        for target, chance in targets.items():
            matrix[position[state], position[target]] += chance

    def label(state: tuple) -> str:
        if state[0] == "start":
            return "Start"
        if state[0] == "decide":
            return f"Roll {state[1]}: locked {format_dice(state[2])}, rolled {format_dice(state[3])}"
        if state[0] == "score":
            return f"Score {state[1]}"
        return "Bust" if state[0] == "bust" else "No score"

    def group(state: tuple) -> str:
        if state[0] == "decide":
            return f"Deciding after roll {state[1]}"
        return label(state)

    worth = np.zeros(len(order))
    for state, index in position.items():
        if state[0] == "score":
            worth[index] = state[1]
        elif state[0] == "bust":
            worth[index] = values.bust
        elif state[0] == "no_score":
            worth[index] = values.no_score
    return {
        "states": order,
        "labels": [label(state) for state in order],
        "groups": [group(state) for state in order],
        "matrix": matrix,
        "worth": worth,
        "start": position[start],
    }
