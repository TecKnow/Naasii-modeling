"""Exact best play for a Naasii turn, by working backwards from the last roll.

A turn is a *Markov decision process*: a chain of chance steps (rolls) with a
decision (stop, or which dice to lock) after each one. Because a turn has at
most four rolls we can solve it exactly by *backward induction*:

1. After the last roll there is nothing left to decide, so every final
   position has a known worth.
2. Just before the last roll, the worth of "lock these dice and roll" is the
   average worth of everything that roll could produce.
3. One step earlier, the player simply picks whichever choice has the highest
   worth, and so on back to the first roll.

The work is organised around three facts that keep it small enough to run in
seconds:

* Only *how many* dice show each face matters, never which die is which.
* Just before a roll, the only things that matter are the locked dice and how
  many white dice are about to be rolled.
* The Crow dice matter only through which just-rolled dice survive them, so
  their effect can be folded into the probability of each surviving group.

``solve_turn`` is checked in the tests against a slow, obviously-correct
solver that follows :mod:`naasii.game` one outcome at a time.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from naasii.game import (
    STANDARD_RULES,
    Dice,
    Scorecard,
    TurnRules,
    TurnState,
    TurnValues,
    sorted_dice,
    sub_multisets,
)


class DiceSpace:
    """Every possible group of up to ``max_dice`` dice, numbered for fast lookup.

    Groups are ordered by size, so "all groups of at most n dice" is always the
    first ``cum[n]`` entries.
    """

    def __init__(self, sides: int, max_dice: int):
        self.sides = sides
        self.max_dice = max_dice
        self.base = max_dice + 1
        self.place = self.base ** np.arange(sides, dtype=np.int64)

        level_dice = []
        for size in range(max_dice + 1):
            combos = list(itertools.combinations_with_replacement(range(sides), size))
            level_dice.append(np.array(combos, dtype=np.int16).reshape(len(combos), size))
        self.level_dice = level_dice
        self.level_size = [len(dice) for dice in level_dice]
        self.offset = np.concatenate([[0], np.cumsum(self.level_size)]).astype(np.int64)
        self.cum = self.offset[1:]  # cum[n] = number of groups with at most n dice
        self.n = int(self.offset[-1])

        counts = np.zeros((self.n, sides), dtype=np.int16)
        for size, dice in enumerate(level_dice):
            rows = np.arange(len(dice)) + self.offset[size]
            for column in range(size):
                np.add.at(counts, (rows, dice[:, column]), 1)
        self.counts = counts
        self.size = counts.sum(axis=1)
        self.keys = counts.astype(np.int64) @ self.place
        self._order = np.argsort(self.keys)
        self._sorted_keys = self.keys[self._order]

        self.wilds = counts[:, -1].astype(np.int64)
        self.distinct_plain = (counts[:, :-1] > 0).sum(axis=1)
        log_fact = np.array([math.lgamma(k + 1) for k in range(max_dice + 2)])
        self.arrangements = np.rint(
            np.exp(log_fact[self.size] - log_fact[counts].sum(axis=1))
        )

        # add[i, f]: the group you get by adding one die showing face f (n = none).
        self.add = np.full((self.n, sides), self.n, dtype=np.int32)
        can_grow = self.size < max_dice
        for face in range(sides):
            self.add[can_grow, face] = self._find(self.keys[can_grow] + self.place[face])

        # drop_wild[j][i]: the group left after giving up j wilds (n = not enough).
        drop = np.full(self.n + 1, self.n, dtype=np.int32)
        has_wild = self.wilds > 0
        drop[:-1][has_wild] = self._find(self.keys[has_wild] - self.place[-1])
        self.drop_wild = [np.arange(self.n + 1, dtype=np.int32)]
        for _ in range(max_dice):
            self.drop_wild.append(drop[self.drop_wild[-1]])

        # Within each size level: the row reached by removing one die of each face.
        self.down = []
        self.parent = []
        self.last_die = []
        for size, dice in enumerate(level_dice):
            rows = np.arange(len(dice)) + self.offset[size]
            down = np.full((len(dice), sides), -1, dtype=np.int32)
            if size > 0:
                for face in range(sides):
                    has = self.counts[rows, face] > 0
                    down[has, face] = (
                        self._find(self.keys[rows[has]] - self.place[face])
                        - self.offset[size - 1]
                    )
                last = dice[:, -1].astype(np.int64)
                self.parent.append(down[np.arange(len(dice)), last])
                self.last_die.append(last)
            else:
                self.parent.append(np.zeros(0, dtype=np.int32))
                self.last_die.append(np.zeros(0, dtype=np.int64))
            self.down.append(down)

    def _find(self, keys: np.ndarray) -> np.ndarray:
        return self._order[np.searchsorted(self._sorted_keys, keys)].astype(np.int32)

    def index(self, dice) -> int:
        """The number of a group of dice given as face values ``1..sides``."""
        key = 0
        for die in dice:
            key += int(self.place[int(die) - 1])
        position = int(np.searchsorted(self._sorted_keys, key))
        if position >= self.n or self._sorted_keys[position] != key:
            raise ValueError(f"not a valid group of dice: {dice!r}")
        return int(self._order[position])

    def dice(self, index: int) -> Dice:
        """The group of dice (as face values) with this number."""
        return tuple(
            face + 1
            for face in range(self.sides)
            for _ in range(int(self.counts[index, face]))
        )

    def sum_levels(self, widths: list[int]) -> list[np.ndarray]:
        """``levels[s][x, L]`` = number of the group "L plus the dice of x".

        ``x`` runs over the groups of exactly ``s`` dice and ``L`` over the
        first ``widths[s]`` groups.
        """
        levels = [np.arange(widths[0], dtype=np.int32)[None, :]]
        for size in range(1, len(widths)):
            previous = levels[-1][self.parent[size], : widths[size]]
            levels.append(self.add[previous, self.last_die[size][:, None]])
        return levels


@lru_cache(maxsize=4)
def dice_space(sides: int, max_dice: int) -> DiceSpace:
    return DiceSpace(sides, max_dice)


@dataclass(frozen=True)
class StopTable:
    """For every group of white dice: the best legal score, if there is one."""

    worth: np.ndarray  # size minus box price; -inf when nothing can be scored
    points: np.ndarray  # dice counted by the best option (0 when none)
    is_run: np.ndarray  # True when the best option is a run


def stop_table(space: DiceSpace, values: TurnValues, rules: TurnRules) -> StopTable:
    """Vectorised version of :func:`naasii.game.best_option` for every group."""
    plain = rules.sides - 1
    counts = space.counts
    wilds = space.wilds
    card = values.scorecard

    best_worth = np.full(space.n, -np.inf)
    best_points = np.zeros(space.n, dtype=np.int64)
    best_is_run = np.zeros(space.n, dtype=bool)

    for face in rules.faces:
        if face not in card.open_sets:
            continue
        size = counts[:, face - 1] + wilds
        worth = np.where(size >= rules.min_pattern, size - values.price("set", face), -np.inf)
        better = worth > best_worth + 1e-12
        best_worth = np.where(better, worth, best_worth)
        best_points = np.where(better, size, best_points)

    # Runs depend only on which plain faces are present and how many wilds.
    masks = np.arange(1 << plain)
    bit_count = np.array([bin(mask).count("1") for mask in masks])
    wild_axis = np.arange(space.max_dice + 1)
    longest = np.zeros((len(masks), len(wild_axis), plain), dtype=np.int64)
    for low in range(1, plain + 1):
        for high in range(low + rules.min_pattern - 1, plain + 1):
            length = high - low + 1
            span = ((1 << length) - 1) << (low - 1)
            missing = length - bit_count[masks & span]
            feasible = missing[:, None] <= wild_axis[None, :]
            for box in range(low, high + 1):
                if box in card.open_runs:
                    longest[:, :, box - 1] = np.maximum(
                        longest[:, :, box - 1], np.where(feasible, length, 0)
                    )
    run_worth = np.full((len(masks), len(wild_axis)), -np.inf)
    run_points = np.zeros((len(masks), len(wild_axis)), dtype=np.int64)
    for box in sorted(card.open_runs):
        length = longest[:, :, box - 1]
        worth = np.where(length > 0, length - values.price("run", box), -np.inf)
        better = worth > run_worth + 1e-12
        run_worth = np.where(better, worth, run_worth)
        run_points = np.where(better, length, run_points)

    presence = (counts[:, :-1] > 0).astype(np.int64) @ (1 << np.arange(plain))
    group_run_worth = run_worth[presence, wilds]
    group_run_points = run_points[presence, wilds]
    better = group_run_worth > best_worth + 1e-12
    best_worth = np.where(better, group_run_worth, best_worth)
    best_points = np.where(better, group_run_points, best_points)
    best_is_run = better
    return StopTable(best_worth, best_points, best_is_run)


def _surjections(dice: int, faces: int) -> int:
    """Ways for ``dice`` dice to show exactly a given set of ``faces`` faces."""
    return sum(
        (-1) ** i * math.comb(faces, i) * (faces - i) ** dice for i in range(faces + 1)
    )


def survivor_coefficients(rules: TurnRules, rolled: int, crows: int) -> np.ndarray:
    """``coef[s, u]``: chance factor for a surviving group of ``s`` dice with ``u``
    distinct plain faces, when ``rolled`` white dice meet ``crows`` black dice
    that all show plain (non-wild) faces.

    Multiply by the number of arrangements of the surviving group to get the
    probability that exactly that group survives.
    """
    sides = rules.sides
    plain = sides - 1
    coef = np.zeros((rolled + 1, plain + 1))
    for survivors in range(rolled + 1):
        lost = rolled - survivors
        for distinct in range(plain + 1):
            total = 0.0
            for crow_faces in range(min(crows, plain - distinct) + 1):
                if crow_faces == 0 and crows > 0:
                    continue
                ways = math.comb(plain - distinct, crow_faces) * _surjections(
                    crows, crow_faces
                )
                hit = (crow_faces / sides) ** lost if lost else 1.0
                total += ways / plain**crows * hit
            coef[survivors, distinct] = (
                math.comb(rolled, survivors) * total / sides**survivors
            )
    return coef


def outcome_labels(rules: TurnRules = STANDARD_RULES) -> list[str]:
    points = range(rules.min_pattern, rules.max_white(rules.max_rolls) + 1)
    return (
        ["bust", "no_score", "set", "run"]
        + [f"points_{p}" for p in points]
        + [f"ends_roll_{r}" for r in range(1, rules.max_rolls + 1)]
        + ["white_dice_rolled"]
    )


@dataclass
class TurnSolution:
    """The solved turn: the worth of every position under best play."""

    rules: TurnRules
    values: TurnValues
    space: DiceSpace
    stop: StopTable
    # roll_value[r][k][i]: worth of being about to make roll r with locked
    # group i and k white dice in hand (best play from there on).
    roll_value: dict[int, dict[int, np.ndarray]]
    roll_outcomes: dict[int, dict[int, np.ndarray]] | None
    labels: list[str]

    @property
    def value(self) -> float:
        """Expected worth of a whole turn played as well as possible."""
        return float(self.roll_value[1][self.rules.initial_dice][0])

    @property
    def outcomes(self) -> dict[str, float]:
        """Chance of each way the turn can end under best play."""
        if self.roll_outcomes is None:
            raise ValueError("solve with track_outcomes=True to get outcome chances")
        row = self.roll_outcomes[1][self.rules.initial_dice][0]
        return {label: float(p) for label, p in zip(self.labels, row)}

    @property
    def expected_white_dice_rolled(self) -> float:
        """Average number of white dice thrown in a turn, counting every re-roll."""
        return self.outcomes["white_dice_rolled"]

    @property
    def expected_points(self) -> float:
        outcomes = self.outcomes
        return sum(
            int(label.split("_")[1]) * p
            for label, p in outcomes.items()
            if label.startswith("points_")
        )

    def stop_worth(self, dice) -> float | None:
        """Worth of stopping with these white dice, or None if nothing can be scored."""
        worth = self.stop.worth[self.space.index(dice)]
        return None if not np.isfinite(worth) else float(worth)

    def continue_worth(self, roll: int, locked, to_roll: int) -> float:
        """Worth of making roll number ``roll`` with ``locked`` set aside and
        ``to_roll`` white dice in hand."""
        return float(self.roll_value[roll][to_roll][self.space.index(locked)])

    def choices(self, roll: int, locked, rolled) -> list[tuple[str | Dice, float]]:
        """Every legal choice at a decision point with its worth, best first.

        Each entry is ``("stop", worth)`` or ``(dice_to_lock, worth)``.
        """
        locked = sorted_dice(locked)
        rolled = sorted_dice(rolled)
        ranked: list[tuple[str | Dice, float]] = []
        stop = self.stop_worth(locked + rolled)
        last = roll >= self.rules.max_rolls
        if stop is not None:
            ranked.append(("stop", stop))
        elif last:
            ranked.append(("stop", self.values.no_score))
        if not last:
            for lock in sub_multisets(rolled):
                to_roll = len(rolled) - len(lock) + self.rules.added_dice
                worth = self.continue_worth(roll + 1, sorted_dice(locked + lock), to_roll)
                ranked.append((lock, worth))
        ranked.sort(key=lambda item: (-item[1], item[0] != "stop"))
        return ranked

    def best_choice(self, roll: int, locked, rolled) -> tuple[str | Dice, float]:
        return self.choices(roll, locked, rolled)[0]

    def policy(self):
        """Best play as a policy that :func:`naasii.game.play_turn` can use."""

        def best_play(state: TurnState):
            return self.best_choice(state.roll, state.locked, state.rolled)[0]

        return best_play


def solve_turn(
    values: TurnValues | None = None,
    rules: TurnRules = STANDARD_RULES,
    track_outcomes: bool = False,
) -> TurnSolution:
    """Solve a whole turn exactly by backward induction.

    With ``track_outcomes=True`` the solver also follows *how* the turn ends
    under best play (bust, no score, points scored, which roll it ends on).
    """
    values = values if values is not None else TurnValues(Scorecard.fresh(rules))
    sides = rules.sides
    last_roll = rules.max_rolls
    space = dice_space(sides, rules.max_white(last_roll))
    cum = space.cum
    n = space.n
    stop = stop_table(space, values, rules)
    labels = outcome_labels(rules)
    n_out = len(labels)
    i_bust, i_none, i_set, i_run = 0, 1, 2, 3
    i_points = 4 - rules.min_pattern  # index of "points_p" is i_points + p
    i_ends = 4 + (rules.max_white(last_roll) - rules.min_pattern + 1) - 1  # + roll

    # Outcome one-hots for stopping on each group (without the "ends on roll" part).
    stop_outcome = None
    if track_outcomes:
        stop_outcome = np.zeros((n, n_out), dtype=np.float32)
        can = np.isfinite(stop.worth)
        rows = np.flatnonzero(can)
        stop_outcome[rows, np.where(stop.is_run[rows], i_run, i_set)] = 1.0
        stop_outcome[rows, i_points + stop.points[rows]] = 1.0

    def ending(index: int, roll: int) -> np.ndarray:
        vector = np.zeros(n_out, dtype=np.float32)
        vector[index] = 1.0
        vector[i_ends + roll] = 1.0
        return vector

    roll_value: dict[int, dict[int, np.ndarray]] = {}
    roll_outcomes: dict[int, dict[int, np.ndarray]] = {}

    for roll in range(last_roll, 0, -1):
        max_white = rules.max_white(roll)
        crows = rules.black_dice(roll)
        k_min = rules.initial_dice if roll == 1 else rules.added_dice
        k_max = max_white if roll == 1 else max_white - 1
        ks = list(range(k_min, k_max + 1))
        is_last = roll == last_roll
        bust_out = ending(i_bust, roll)

        if is_last:
            widths = [int(cum[max_white - max(s, k_min)]) for s in range(k_max + 1)]
        else:
            widths = [int(cum[max_white - s]) for s in range(max_white + 1)]
        sums = space.sum_levels(widths)

        # ---- Decisions after this roll (not needed on the last roll) --------
        post_value: list[np.ndarray | None] = [None] * (max_white + 1)
        post_out: list[np.ndarray | None] = [None] * (max_white + 1)
        if not is_last:
            next_value = roll_value[roll + 1]
            next_out = roll_outcomes.get(roll + 1)
            for s in range(1, max_white + 1):
                ncol = int(cum[max_white - s])
                best = None
                best_out = None
                for t in range(1, s + 1):
                    index = sums[t][:, :ncol]
                    k_next = s - t + rules.added_dice
                    current = next_value[k_next][index]
                    current_out = next_out[k_next][index] if track_outcomes else None
                    if t > 1:
                        down = space.down[t]
                        for face in range(sides):
                            rows = np.flatnonzero(down[:, face] >= 0)
                            if rows.size == 0:
                                continue
                            other = best[down[rows, face]]
                            better = other > current[rows]
                            if track_outcomes:
                                current_out[rows] = np.where(
                                    better[:, :, None],
                                    best_out[down[rows, face]],
                                    current_out[rows],
                                )
                            current[rows] = np.where(better, other, current[rows])
                    best, best_out = current, current_out
                index = sums[s][:, :ncol]
                stop_here = stop.worth[index]
                take_stop = stop_here >= best
                post_value[s] = np.where(take_stop, stop_here, best)
                if track_outcomes:
                    stopped = stop_outcome[index]
                    stopped[:, :, i_ends + roll] = 1.0
                    post_out[s] = np.where(take_stop[:, :, None], stopped, best_out)

        # ---- Average over everything the roll can do -----------------------
        if is_last:
            final_worth = np.concatenate(
                [np.where(np.isfinite(stop.worth), stop.worth, values.no_score), [values.bust]]
            )
            if track_outcomes:
                final_out = np.zeros((n + 1, n_out), dtype=np.float32)
                final_out[:n] = stop_outcome
                final_out[:n, i_none] = ~np.isfinite(stop.worth)
                final_out[n, i_bust] = 1.0
                final_out[:, i_ends + roll] = 1.0

        width_f = int(cum[max_white - k_min])
        value_acc = {k: np.zeros(width_f) for k in ks}
        out_acc = {k: np.zeros((width_f, n_out)) for k in ks} if track_outcomes else None
        crow_chance = [
            math.comb(crows, j) * (1 / sides) ** j * (1 - 1 / sides) ** (crows - j)
            for j in range(crows + 1)
        ]
        coef = {
            (k, j): survivor_coefficients(rules, k, crows - j)
            for k in ks
            for j in range(crows + 1)
        }

        for s in range(0, k_max + 1):
            ks_here = [k for k in ks if k >= s]
            if not ks_here:
                continue
            ncol = int(cum[max_white - max(s, k_min)])
            rows_global = np.arange(space.level_size[s]) + space.offset[s]
            arrangements = space.arrangements[rows_global]
            distinct = space.distinct_plain[rows_global]
            row_wilds = space.wilds[rows_global]
            col_wilds = space.wilds[:ncol]
            n_rows = len(rows_global)
            all_wild_row = (
                int(np.flatnonzero(row_wilds == s)[0]) if s > 0 else None
            )

            for j in range(crows + 1):
                weights = np.stack(
                    [
                        crow_chance[j] * arrangements * coef[(k, j)][s, distinct]
                        for k in ks_here
                    ]
                )
                if s > 0 and is_last:
                    # Work through the surviving groups in slices to keep memory small.
                    step = max(1, 1_500_000 // ncol)
                    for start in range(0, n_rows, step):
                        rows = slice(start, min(start + step, n_rows))
                        index = space.drop_wild[j][sums[s][rows, :ncol]]
                        part = final_worth[index]
                        part_out = final_out[index] if track_outcomes else None
                        if j >= s and rows.start <= all_wild_row < rows.stop:
                            # Every surviving die was a wild given up to the Crows.
                            gone = col_wilds <= j - s
                            part[all_wild_row - rows.start, gone] = values.bust
                            if track_outcomes:
                                part_out[all_wild_row - rows.start, gone] = bust_out
                        spread = weights[:, rows] @ part
                        for position, k in enumerate(ks_here):
                            value_acc[k][:ncol] += spread[position]
                        if track_outcomes:
                            spread_out = np.tensordot(
                                weights[:, rows].astype(np.float32), part_out, axes=(1, 0)
                            )
                            for position, k in enumerate(ks_here):
                                out_acc[k][:ncol] += spread_out[position]
                    continue

                worth = np.full((n_rows, ncol), float(values.bust))
                out = None
                if track_outcomes:
                    out = np.empty((n_rows, ncol, n_out), dtype=np.float32)
                    out[:] = bust_out
                if s > 0:
                    used_locked = np.minimum(j, col_wilds)
                    for t in range(j + 1):
                        cols = np.flatnonzero(used_locked == t)
                        q = j - t  # wilds given up from the dice just rolled
                        if cols.size == 0 or s - q <= 0:
                            continue
                        rows = np.flatnonzero(row_wilds >= q)
                        if rows.size == 0:
                            continue
                        new_rows = rows
                        for step in range(q):
                            new_rows = space.down[s - step][new_rows, sides - 1]
                        new_cols = space.drop_wild[t][cols]
                        grid = np.ix_(new_rows, new_cols)
                        worth[np.ix_(rows, cols)] = post_value[s - q][grid]
                        if track_outcomes:
                            out[np.ix_(rows, cols)] = post_out[s - q][grid]

                spread = weights @ worth
                for position, k in enumerate(ks_here):
                    value_acc[k][:ncol] += spread[position]
                if track_outcomes:
                    spread_out = np.tensordot(weights.astype(np.float32), out, axes=(1, 0))
                    for position, k in enumerate(ks_here):
                        out_acc[k][:ncol] += spread_out[position]

        roll_value[roll] = value_acc
        if track_outcomes:
            for k in ks:
                # Not a chance but a running count: white dice thrown from here on.
                out_acc[k][:, n_out - 1] += k
            roll_outcomes[roll] = {k: v.astype(np.float32) for k, v in out_acc.items()}

    return TurnSolution(
        rules=rules,
        values=values,
        space=space,
        stop=stop,
        roll_value=roll_value,
        roll_outcomes=roll_outcomes if track_outcomes else None,
        labels=labels,
    )


# ---------------------------------------------------------------------------
# A slow reference solver, used by the tests on small versions of the game.
# ---------------------------------------------------------------------------


def reference_turn_value(values: TurnValues, rules: TurnRules) -> float:
    """Best expected worth of a turn, computed one outcome at a time.

    This follows :func:`naasii.game.resolve_roll` and
    :func:`naasii.game.best_option` literally, enumerating every way the dice
    can land. It is only practical for small versions of the game.
    """
    from naasii.game import best_option, resolve_roll

    faces = range(1, rules.sides + 1)

    @lru_cache(maxsize=None)
    def before_roll(roll: int, locked: Dice, to_roll: int) -> float:
        crows = rules.black_dice(roll)
        total = 0.0
        outcomes = 0
        for white in itertools.product(faces, repeat=to_roll):
            for black in itertools.product(faces, repeat=crows):
                outcomes += 1
                result = resolve_roll(locked, white, black, rules)
                if result.busted:
                    total += values.bust
                else:
                    total += after_roll(roll, result.locked, result.rolled)
        return total / outcomes

    @lru_cache(maxsize=None)
    def after_roll(roll: int, locked: Dice, rolled: Dice) -> float:
        stop = best_option(sorted_dice(locked + rolled), values, rules)
        if roll >= rules.max_rolls:
            return stop[1] if stop is not None else values.no_score
        best = stop[1] if stop is not None else -math.inf
        for lock in sub_multisets(rolled):
            to_roll = len(rolled) - len(lock) + rules.added_dice
            best = max(best, before_roll(roll + 1, sorted_dice(locked + lock), to_roll))
        return best

    return before_roll(1, (), rules.initial_dice)
