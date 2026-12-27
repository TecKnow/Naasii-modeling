"""The rules of a full Naasii turn: scorecards, Crow dice, and playing a turn.

Everything here is written directly from the rules, one case at a time, so that
it is easy to read and check. The fast exact solver in :mod:`naasii.solver` is
tested against these functions.

Conventions
-----------
* Dice are plain integers ``1..sides``. The top face (12 in the real game) is wild.
* A group of dice is a sorted tuple, for example ``(3, 3, 7, 12)``.
* White (Coyote) dice can be locked. Black (Crow) dice never are.
"""

from __future__ import annotations

import itertools
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field

import numpy as np

Dice = tuple[int, ...]


@dataclass(frozen=True)
class TurnRules:
    """The numbers that define a turn. The defaults are the real game."""

    sides: int = 12
    initial_dice: int = 3
    added_dice: int = 2
    max_rolls: int = 4
    min_pattern: int = 3

    @property
    def wild(self) -> int:
        return self.sides

    @property
    def faces(self) -> range:
        """The ordinary (non-wild) faces, which are also the scorecard rows."""
        return range(1, self.sides)

    def max_white(self, roll: int) -> int:
        """Most white dice that can be in play once roll number ``roll`` is made."""
        return self.initial_dice + self.added_dice * (roll - 1)

    def black_dice(self, roll: int) -> int:
        """Black dice thrown on roll number ``roll`` (none on the first roll)."""
        return roll - 1


STANDARD_RULES = TurnRules()

# Rounds per player count, and therefore how many boxes of each kind stay open.
ROUNDS_BY_PLAYERS = {2: 11, 3: 8, 4: 6, 5: 5}


@dataclass(frozen=True)
class Scorecard:
    """Which Set boxes and Run boxes are still open (not crossed off)."""

    open_sets: frozenset[int]
    open_runs: frozenset[int]

    @classmethod
    def fresh(cls, rules: TurnRules = STANDARD_RULES) -> Scorecard:
        return cls(frozenset(rules.faces), frozenset(rules.faces))

    @classmethod
    def from_open(cls, sets: Iterable[int], runs: Iterable[int]) -> Scorecard:
        return cls(frozenset(sets), frozenset(runs))

    def without_set(self, face: int) -> Scorecard:
        return Scorecard(self.open_sets - {face}, self.open_runs)

    def without_run(self, face: int) -> Scorecard:
        return Scorecard(self.open_sets, self.open_runs - {face})

    def without(self, kind: str, box: int) -> Scorecard:
        return self.without_set(box) if kind == "set" else self.without_run(box)

    @property
    def open_box_count(self) -> int:
        return len(self.open_sets) + len(self.open_runs)


@dataclass(frozen=True)
class ScoreOption:
    """One legal way to score: cross off ``box`` in the ``kind`` column for ``size`` points."""

    kind: str  # "set" or "run"
    box: int
    size: int
    low: int  # lowest face of the pattern (equals ``box`` for a set)
    high: int  # highest face of the pattern (equals ``box`` for a set)


@dataclass(frozen=True)
class TurnValues:
    """What each way of ending a turn is worth, in points.

    ``bust`` and ``no_score`` default to the Nizi those endings pay, at the
    game-end rate of one point per three Nizi. ``set_prices`` and ``run_prices``
    say how much future value is given up by crossing a box off (zero when we
    only care about this turn).
    """

    scorecard: Scorecard = field(default_factory=Scorecard.fresh)
    bust: float = 1.0
    no_score: float = 4.0 / 3.0
    set_prices: Mapping[int, float] = field(default_factory=dict)
    run_prices: Mapping[int, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # Whole numbers are welcome as inputs but everything downstream is a float.
        object.__setattr__(self, "bust", float(self.bust))
        object.__setattr__(self, "no_score", float(self.no_score))

    def price(self, kind: str, box: int) -> float:
        prices = self.set_prices if kind == "set" else self.run_prices
        return float(prices.get(box, 0.0))


def sorted_dice(dice: Iterable[int]) -> Dice:
    return tuple(sorted(int(d) for d in dice))


def scoring_options(
    dice: Iterable[int],
    scorecard: Scorecard,
    rules: TurnRules = STANDARD_RULES,
) -> list[ScoreOption]:
    """Every open box these white dice could cross off, with its best size.

    For each open Set box the size is the number of matching dice plus wilds.
    For each open Run box the size is the longest run that contains that box's
    number, with wilds filling any gaps or extending the ends.
    """
    counts = Counter(dice)
    wilds = counts.get(rules.wild, 0)
    present = {face for face in rules.faces if counts.get(face, 0) > 0}
    options: list[ScoreOption] = []

    for face in rules.faces:
        size = counts.get(face, 0) + wilds
        if face in scorecard.open_sets and size >= rules.min_pattern:
            options.append(ScoreOption("set", face, size, face, face))

    lowest, highest = rules.faces[0], rules.faces[-1]
    best_run: dict[int, tuple[int, int, int]] = {}
    for low in range(lowest, highest + 1):
        for high in range(low + rules.min_pattern - 1, highest + 1):
            length = high - low + 1
            missing = sum(1 for face in range(low, high + 1) if face not in present)
            if missing > wilds:
                continue
            for box in range(low, high + 1):
                if box in scorecard.open_runs and length > best_run.get(box, (0, 0, 0))[0]:
                    best_run[box] = (length, low, high)
    for box, (length, low, high) in sorted(best_run.items()):
        options.append(ScoreOption("run", box, length, low, high))
    return options


def best_option(
    dice: Iterable[int],
    values: TurnValues,
    rules: TurnRules = STANDARD_RULES,
) -> tuple[ScoreOption, float] | None:
    """The scoring option worth the most (size minus the box's price), if any."""
    best: tuple[ScoreOption, float] | None = None
    for option in scoring_options(dice, values.scorecard, rules):
        worth = option.size - values.price(option.kind, option.box)
        if best is None or worth > best[1] + 1e-12:
            best = (option, worth)
    return best


@dataclass(frozen=True)
class RollOutcome:
    """What is left after the Crow dice have had their say."""

    busted: bool
    locked: Dice
    rolled: Dice
    eliminated: Dice = ()
    sacrificed_wilds: int = 0
    reason: str = ""


def resolve_roll(
    locked: Iterable[int],
    white: Iterable[int],
    black: Iterable[int],
    rules: TurnRules = STANDARD_RULES,
) -> RollOutcome:
    """Apply the Crow dice to one roll.

    * Each black die showing an ordinary number eliminates every white die
      *just rolled* that shows the same number. Locked dice are safe.
    * Each black wild is a Bust unless a white wild is given up for it. Locked
      wilds are given up first (that never hurts: a wild still in hand can
      always be locked next, so it is at least as useful as one already locked).
    * If no white die from this roll survives, there is nothing to lock: Bust.
    """
    locked = sorted_dice(locked)
    white = sorted_dice(white)
    black = sorted_dice(black)
    crow_faces = {face for face in black if face != rules.wild}
    black_wilds = sum(1 for face in black if face == rules.wild)

    eliminated = tuple(die for die in white if die in crow_faces)
    survivors = [die for die in white if die not in crow_faces]
    locked_list = list(locked)

    available_wilds = locked_list.count(rules.wild) + survivors.count(rules.wild)
    if black_wilds > available_wilds:
        return RollOutcome(True, locked, tuple(survivors), eliminated, 0, "crow wild")
    for _ in range(black_wilds):
        if rules.wild in locked_list:
            locked_list.remove(rules.wild)
        else:
            survivors.remove(rules.wild)
    if not survivors:
        return RollOutcome(
            True, tuple(locked_list), (), eliminated, black_wilds, "nothing to lock"
        )
    return RollOutcome(
        False, tuple(locked_list), tuple(survivors), eliminated, black_wilds, ""
    )


@dataclass(frozen=True)
class TurnState:
    """A decision point: the roll has been resolved and the player must choose."""

    roll: int
    locked: Dice
    rolled: Dice
    values: TurnValues
    rules: TurnRules = STANDARD_RULES

    @property
    def all_dice(self) -> Dice:
        return sorted_dice(self.locked + self.rolled)

    @property
    def is_last_roll(self) -> bool:
        return self.roll >= self.rules.max_rolls

    def stop_option(self) -> tuple[ScoreOption, float] | None:
        return best_option(self.all_dice, self.values, self.rules)

    def lock_choices(self) -> list[Dice]:
        """Every distinct non-empty group of just-rolled dice that could be locked."""
        return sub_multisets(self.rolled)


def sub_multisets(dice: Iterable[int], include_empty: bool = False) -> list[Dice]:
    """All distinct sub-groups of ``dice`` (order does not matter)."""
    counts = sorted(Counter(dice).items())
    ranges = [range(count + 1) for _, count in counts]
    groups = []
    for picks in itertools.product(*ranges):
        group = tuple(
            face for (face, _), pick in zip(counts, picks) for _ in range(pick)
        )
        if group or include_empty:
            groups.append(group)
    return groups


# A policy looks at a decision point and returns either the string "stop" or the
# group of just-rolled dice to lock before rolling again.
Policy = Callable[[TurnState], "str | Dice"]


@dataclass(frozen=True)
class TurnResult:
    outcome: str  # "score", "bust", or "no_score"
    points: int
    value: float
    rolls: int
    option: ScoreOption | None
    final_dice: Dice
    history: tuple[dict, ...] = ()


def play_turn(
    policy: Policy,
    rng: np.random.Generator,
    values: TurnValues | None = None,
    rules: TurnRules = STANDARD_RULES,
    keep_history: bool = False,
) -> TurnResult:
    """Play one full turn with Crow dice, asking ``policy`` what to do at each step."""
    values = values if values is not None else TurnValues(Scorecard.fresh(rules))
    locked: Dice = ()
    to_roll = rules.initial_dice
    history: list[dict] = []

    for roll in range(1, rules.max_rolls + 1):
        white = sorted_dice(rng.integers(1, rules.sides + 1, size=to_roll))
        crows = rules.black_dice(roll)
        black = sorted_dice(rng.integers(1, rules.sides + 1, size=crows)) if crows else ()
        outcome = resolve_roll(locked, white, black, rules)
        step = {
            "roll": roll,
            "locked_before": locked,
            "white": white,
            "black": black,
            "eliminated": outcome.eliminated,
            "sacrificed_wilds": outcome.sacrificed_wilds,
        }
        if outcome.busted:
            step["action"] = f"bust ({outcome.reason})"
            history.append(step)
            return TurnResult(
                "bust", 0, values.bust, roll, None,
                sorted_dice(outcome.locked + outcome.rolled),
                tuple(history) if keep_history else (),
            )

        state = TurnState(roll, outcome.locked, outcome.rolled, values, rules)
        stop = state.stop_option()
        if state.is_last_roll:
            action: str | Dice = "stop"
        else:
            action = policy(state)
            if action == "stop" and stop is None:
                raise ValueError("policy tried to stop without a legal score")

        if action == "stop":
            step["action"] = "stop"
            history.append(step)
            trail = tuple(history) if keep_history else ()
            if stop is None:
                return TurnResult(
                    "no_score", 0, values.no_score, roll, None, state.all_dice, trail
                )
            option, worth = stop
            return TurnResult(
                "score", option.size, worth, roll, option, state.all_dice, trail
            )

        lock = sorted_dice(action)
        remaining = list(state.rolled)
        for die in lock:
            remaining.remove(die)  # raises if the policy locks a die it does not have
        if not lock:
            raise ValueError("policy must lock at least one die to keep rolling")
        step["action"] = f"lock {lock}"
        history.append(step)
        locked = sorted_dice(state.locked + lock)
        to_roll = len(remaining) + rules.added_dice

    raise AssertionError("a turn always ends by the last roll")


def simulate_turns(
    policy: Policy,
    trials: int,
    seed: int | None = None,
    values: TurnValues | None = None,
    rules: TurnRules = STANDARD_RULES,
) -> dict:
    """Play ``trials`` turns and summarise how they ended."""
    rng = np.random.default_rng(seed)
    points = np.zeros(trials, dtype=np.int64)
    worth = np.zeros(trials)
    rolls = np.zeros(trials, dtype=np.int64)
    outcomes = Counter()
    kinds = Counter()
    for trial in range(trials):
        result = play_turn(policy, rng, values, rules)
        points[trial] = result.points
        worth[trial] = result.value
        rolls[trial] = result.rolls
        outcomes[result.outcome] += 1
        if result.option is not None:
            kinds[result.option.kind] += 1
    return {
        "trials": trials,
        "points": points,
        "values": worth,
        "rolls": rolls,
        "mean_points": float(points.mean()),
        "mean_value": float(worth.mean()),
        "bust_rate": outcomes["bust"] / trials,
        "no_score_rate": outcomes["no_score"] / trials,
        "score_rate": outcomes["score"] / trials,
        "set_share": kinds["set"] / trials,
        "run_share": kinds["run"] / trials,
    }


# ---------------------------------------------------------------------------
# Simple hand-written policies, used as yardsticks for the exact solution.
# ---------------------------------------------------------------------------


def _pattern_dice(state: TurnState) -> Dice:
    """The just-rolled dice that belong to the most promising pattern so far."""
    rules = state.rules
    counts = Counter(state.all_dice)
    wilds = counts.get(rules.wild, 0)
    open_sets = state.values.scorecard.open_sets
    open_runs = state.values.scorecard.open_runs

    set_face, set_size = None, -1
    for face in rules.faces:
        if face in open_sets and counts.get(face, 0) + wilds > set_size:
            set_face, set_size = face, counts.get(face, 0) + wilds

    # Longest stretch of faces we already hold, allowing wilds to fill gaps.
    run_span, run_size = None, -1
    lowest, highest = rules.faces[0], rules.faces[-1]
    for low in range(lowest, highest + 1):
        for high in range(low, highest + 1):
            held = sum(1 for face in range(low, high + 1) if counts.get(face, 0))
            missing = (high - low + 1) - held
            if missing <= wilds and any(b in open_runs for b in range(low, high + 1)):
                size = high - low + 1
                if size > run_size:
                    run_span, run_size = (low, high), size

    keep: list[int] = []
    if set_size >= run_size and set_face is not None:
        keep = [die for die in state.rolled if die in (set_face, rules.wild)]
    elif run_span is not None:
        seen = {die for die in state.locked if die != rules.wild}
        for die in state.rolled:
            if die == rules.wild:
                keep.append(die)
            elif run_span[0] <= die <= run_span[1] and die not in seen:
                keep.append(die)
                seen.add(die)
    if not keep:
        keep = [max(state.rolled, key=lambda die: (die == rules.wild, counts[die]))]
    return sorted_dice(keep)


def make_chaser_policy(stop_at: int = 3) -> Policy:
    """Build on the best pattern so far and stop once it is worth ``stop_at`` points."""

    def policy(state: TurnState) -> str | Dice:
        stop = state.stop_option()
        if stop is not None and stop[0].size >= stop_at:
            return "stop"
        return _pattern_dice(state)

    return policy


def cautious_policy(state: TurnState) -> str | Dice:
    """Stop the moment anything can be scored."""
    return make_chaser_policy(stop_at=0)(state)


def greedy_roller_policy(state: TurnState) -> str | Dice:
    """Never stop early: build the best pattern and always take all four rolls."""
    return _pattern_dice(state)
