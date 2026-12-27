"""The optional Nizi abilities: what each one is worth at a given moment.

The exact solver in :mod:`naasii.solver` knows the worth of every position when
no abilities are used. This module asks a one-step question on top of it: if I
buy one ability now and then carry on with ordinary best play, how much better
off am I? That is a lower bound on what the abilities are really worth, because
a player who plans around them could do better still.

How the ability chart is read here (the rulebook is brief, so these are
interpretations):

* Abilities are bought after a roll that did not Bust, before choosing what to
  lock. "Unlocked" dice are the white dice from that roll that survived.
* Adjust moves any one white die up or down by one, without wrapping around.
* Flip turns a die to its opposite face; opposite faces add up to ``sides + 1``.
* Re-Roll and Evade throw white dice again without the Crow dice.
* Pair and Score remove white dice and pay Nizi back: 4 for a matching pair
  and 3 for a wild, so they come out 2 and 1 Nizi ahead.
* Small and Repeat end the turn by scoring.
"""

from __future__ import annotations

import itertools
from collections import Counter
from dataclasses import dataclass, replace
from typing import Callable

import numpy as np

from naasii.game import (
    Dice,
    Scorecard,
    TurnValues,
    best_option,
    resolve_roll,
    sorted_dice,
)
from naasii.solver import TurnSolution

ABILITY_COSTS = {
    "Adjust": 1,
    "Re-Roll": 1,
    "Flip": 1,
    "Pair": 2,
    "Small": 2,
    "Score": 2,
    "Repeat": 3,
    "Evade": 3,
    "Wild": 3,
}
ABILITY_PAYBACK = {"Pair": 4, "Score": 3}
NIZI_WORTH = 1.0 / 3.0
EVADE_SAMPLES = 300


@dataclass(frozen=True)
class AbilityOption:
    """One way of using one ability, and what it is worth."""

    ability: str
    detail: str
    nizi_cost: int
    nizi_payback: int
    worth: float  # expected worth of the turn afterwards, Nizi spent included
    gain: float  # worth minus the worth of buying nothing
    # For abilities that change the dice: draw the new (locked, rolled) groups.
    apply: Callable[[np.random.Generator], tuple[Dice, Dice]] | None = None
    # For abilities that end the turn: the points scored.
    points: int | None = None
    dice_thrown: int = 0  # white dice thrown again (Re-Roll and Evade)


def position_worths(
    solution: TurnSolution, roll: int, locked: Dice, rolled: np.ndarray
) -> np.ndarray:
    """Worth under ordinary best play of many positions that share ``locked``.

    ``rolled`` has one row per position and one column per unlocked die.
    """
    rules, space = solution.rules, solution.space
    rolled = np.asarray(rolled, dtype=np.int64).reshape(len(rolled), -1)
    count, width = rolled.shape
    groups = np.empty((1 << width, count), dtype=np.int64)
    groups[0] = space.index(locked)
    for mask in range(1, 1 << width):
        low = mask & -mask
        groups[mask] = space.add[groups[mask ^ low], rolled[:, low.bit_length() - 1] - 1]
    stop = solution.stop.worth[groups[-1]]
    if roll >= rules.max_rolls:
        return np.where(np.isfinite(stop), stop, solution.values.no_score)
    best = stop.copy()
    first = 0 if width == 0 else 1  # with nothing unlocked, just roll the new dice
    for mask in range(first, 1 << width):
        to_roll = width - mask.bit_count() + rules.added_dice
        best = np.maximum(best, solution.roll_value[roll + 1][to_roll][groups[mask]])
    return best


def position_worth(solution: TurnSolution, roll: int, locked: Dice, rolled: Dice) -> float:
    return float(position_worths(solution, roll, sorted_dice(locked), [list(rolled)])[0])


def _faces(dice: Dice) -> str:
    return " ".join(str(die) for die in dice) if dice else "nothing"


def ability_options(
    solution: TurnSolution,
    roll: int,
    locked: Dice,
    rolled: Dice,
    eliminated: int = 0,
    nizi_worth: float = NIZI_WORTH,
    abilities: tuple[str, ...] | None = None,
) -> list[AbilityOption]:
    """The best use of each ability at this decision point, best first.

    ``eliminated`` is how many white dice the Crow dice removed on this roll
    (only Evade needs it). Each ability appears at most once, with its best use.
    """
    rules, values = solution.rules, solution.values
    locked, rolled = sorted_dice(locked), sorted_dice(rolled)
    sides, wild = rules.sides, rules.wild
    wanted = set(ABILITY_COSTS if abilities is None else abilities)
    base = position_worth(solution, roll, locked, rolled)
    best: dict[str, AbilityOption] = {}

    def offer(ability, detail, worth, apply=None, points=None, dice_thrown=0):
        cost = ABILITY_COSTS[ability]
        payback = ABILITY_PAYBACK.get(ability, 0)
        net = worth + (payback - cost) * nizi_worth
        if ability not in best or net > best[ability].worth + 1e-12:
            best[ability] = AbilityOption(
                ability, detail, cost, payback, net, net - base, apply, points, dice_thrown
            )

    def fixed(new_locked, new_rolled):
        return lambda rng: (sorted_dice(new_locked), sorted_dice(new_rolled))

    def swap(dice, position, face):
        return dice[:position] + (face,) + dice[position + 1 :]

    def first_positions(dice):
        return [dice.index(face) for face in sorted(set(dice))]

    # Abilities that change unlocked dice in a fixed way, scored in one batch.
    changes: list[tuple[str, str, Dice]] = []
    for position in first_positions(rolled):
        face = rolled[position]
        if "Adjust" in wanted:
            for new in (face - 1, face + 1):
                if 1 <= new <= sides:
                    changes.append(
                        ("Adjust", f"change an unlocked {face} to {new}", swap(rolled, position, new))
                    )
        if "Wild" in wanted and face != wild:
            changes.append(("Wild", f"turn an unlocked {face} into a {wild}", swap(rolled, position, wild)))
    if "Flip" in wanted:
        for size in (1, 2):
            for picked in set(itertools.combinations(range(len(rolled)), size)):
                new = rolled
                for position in picked:
                    new = swap(new, position, sides + 1 - new[position])
                shown = _faces(tuple(rolled[p] for p in picked))
                changes.append(("Flip", f"flip {shown} to {_faces(tuple(new[p] for p in picked))}", new))
    if changes:
        worths = position_worths(solution, roll, locked, [list(new) for _, _, new in changes])
        for (ability, detail, new), worth in zip(changes, worths):
            offer(ability, detail, float(worth), fixed(locked, new))

    if "Adjust" in wanted:
        for position in first_positions(locked):
            face = locked[position]
            for new in (face - 1, face + 1):
                if 1 <= new <= sides:
                    new_locked = sorted_dice(swap(locked, position, new))
                    worth = position_worth(solution, roll, new_locked, rolled)
                    offer("Adjust", f"change a locked {face} to {new}", worth, fixed(new_locked, rolled))

    # Abilities that throw dice again: average over every way they can land.
    if "Re-Roll" in wanted and rolled:
        seen = set()
        for size in (1, 2):
            for picked in itertools.combinations(range(len(rolled)), size):
                thrown = tuple(rolled[p] for p in picked)
                if thrown in seen:
                    continue
                seen.add(thrown)
                kept = [die for p, die in enumerate(rolled) if p not in picked]
                landings = np.array(list(itertools.product(range(1, sides + 1), repeat=size)))
                rows = np.column_stack([np.tile(kept, (len(landings), 1)), landings])
                worth = float(position_worths(solution, roll, locked, rows).mean())

                def reroll(rng, kept=tuple(kept), size=size):
                    return locked, sorted_dice(kept + tuple(rng.integers(1, sides + 1, size=size)))

                offer("Re-Roll", f"re-roll {_faces(thrown)}", worth, reroll, dice_thrown=size)

    if "Evade" in wanted and eliminated > 0:
        if sides**eliminated <= 2 * EVADE_SAMPLES:
            landings = np.array(list(itertools.product(range(1, sides + 1), repeat=eliminated)))
        else:
            landings = np.random.default_rng(12345).integers(
                1, sides + 1, size=(EVADE_SAMPLES, eliminated)
            )
        rows = np.column_stack([np.tile(rolled, (len(landings), 1)), landings])
        worth = float(position_worths(solution, roll, locked, rows).mean())

        def evade(rng):
            return locked, sorted_dice(rolled + tuple(rng.integers(1, sides + 1, size=eliminated)))

        offer("Evade", f"re-roll the {eliminated} eliminated", worth, evade, dice_thrown=eliminated)

    # Abilities that give dice up for Nizi.
    def removals(face, how_many):
        for from_rolled in range(how_many + 1):
            from_locked = how_many - from_rolled
            if rolled.count(face) >= from_rolled and locked.count(face) >= from_locked:
                new_rolled, new_locked = list(rolled), list(locked)
                for _ in range(from_rolled):
                    new_rolled.remove(face)
                for _ in range(from_locked):
                    new_locked.remove(face)
                where = {0: "locked", how_many: "unlocked"}.get(from_rolled, "one locked, one unlocked")
                yield tuple(new_locked), tuple(new_rolled), where

    everything = Counter(locked + rolled)
    if "Pair" in wanted:
        for face, held in everything.items():
            if held >= 2:
                for new_locked, new_rolled, where in removals(face, 2):
                    worth = position_worth(solution, roll, new_locked, new_rolled)
                    offer("Pair", f"give up a pair of {face}s ({where})", worth, fixed(new_locked, new_rolled))
    if "Score" in wanted and everything[wild]:
        for new_locked, new_rolled, where in removals(wild, 1):
            worth = position_worth(solution, roll, new_locked, new_rolled)
            offer("Score", f"give up a {wild} ({where})", worth, fixed(new_locked, new_rolled))

    # Abilities that end the turn by scoring.
    all_dice = sorted_dice(locked + rolled)
    normal = best_option(all_dice, values, rules)
    if "Small" in wanted and normal is None and rules.min_pattern > 2:
        small = best_option(all_dice, values, replace(rules, min_pattern=2))
        if small is not None:
            option, worth = small
            offer("Small", f"score a {option.kind} of {option.size} in box {option.box}", worth, points=option.size)
    if "Repeat" in wanted:
        anywhere = best_option(all_dice, TurnValues(Scorecard.fresh(rules)), rules)
        if anywhere is not None and (normal is None or anywhere[0].size > normal[0].size):
            option = anywhere[0]
            offer(
                "Repeat",
                f"score a {option.kind} of {option.size} in a crossed-off box",
                float(option.size),
                points=option.size,
            )

    return sorted(best.values(), key=lambda option: -option.worth)


def play_turn_with_abilities(
    solution: TurnSolution,
    rng: np.random.Generator,
    nizi_worth: float = NIZI_WORTH,
    abilities: tuple[str, ...] | None = None,
    max_purchases: int = 6,
    nizi_available: int | None = None,
) -> dict:
    """Play one turn, buying an ability whenever it beats buying nothing.

    After each purchase the position is looked at afresh, so abilities can be
    chained. Between purchases the dice are played by ordinary best play.

    ``nizi_available`` is the Nizi in hand at the start of the turn; abilities
    that cost more than is left cannot be bought. ``None`` means no limit.
    """
    rules, values = solution.rules, solution.values
    locked: Dice = ()
    to_roll = rules.initial_dice
    nizi = 0
    thrown = 0
    bought: list[tuple[str, float]] = []

    def finish(outcome, points, worth):
        return {
            "outcome": outcome,
            "points": points,
            "nizi": nizi,
            "value": worth + nizi * nizi_worth,
            "bought": bought,
            "white_dice_thrown": thrown,
        }

    for roll in range(1, rules.max_rolls + 1):
        white = rng.integers(1, rules.sides + 1, size=to_roll)
        thrown += to_roll
        crows = rules.black_dice(roll)
        black = rng.integers(1, rules.sides + 1, size=crows) if crows else ()
        result = resolve_roll(locked, white, black, rules)
        if result.busted:
            return finish("bust", 0, values.bust)
        locked, rolled = result.locked, result.rolled
        eliminated = len(result.eliminated)

        for _ in range(max_purchases):
            options = ability_options(
                solution, roll, locked, rolled, eliminated, nizi_worth, abilities
            )
            if nizi_available is not None:
                options = [o for o in options if o.nizi_cost <= nizi_available + nizi]
            if not options or options[0].gain <= 1e-9:
                break
            option = options[0]
            nizi += option.nizi_payback - option.nizi_cost
            bought.append((option.ability, option.gain))
            if option.points is not None:
                return finish("score", option.points, option.worth - (option.nizi_payback - option.nizi_cost) * nizi_worth)
            locked, rolled = option.apply(rng)
            thrown += option.dice_thrown
            if option.ability == "Evade":
                eliminated = 0

        choice, worth = _best_choice(solution, roll, locked, rolled)
        if choice == "stop":
            scored = best_option(sorted_dice(locked + rolled), values, rules)
            if scored is None:
                return finish("no_score", 0, values.no_score)
            return finish("score", scored[0].size, scored[1])
        locked = sorted_dice(locked + choice)
        to_roll = len(rolled) - len(choice) + rules.added_dice
    raise AssertionError("a turn always ends by the last roll")


def _best_choice(solution: TurnSolution, roll: int, locked: Dice, rolled: Dice):
    if not rolled and roll < solution.rules.max_rolls:
        if solution.stop_worth(locked) is None:
            return (), 0.0
        stop = solution.stop_worth(locked)
        go = solution.continue_worth(roll + 1, locked, solution.rules.added_dice)
        return ("stop", stop) if stop >= go else ((), go)
    return solution.best_choice(roll, locked, rolled)
