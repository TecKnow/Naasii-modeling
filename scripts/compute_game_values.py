"""Estimate what each scorecard box is worth over a whole game.

This is the slow, offline half of the whole-game notebook. It works backwards
through the rounds of a game. For each "rounds still to play" count it

1. builds a sample of realistic scorecards for that point in the game,
2. solves the turn exactly for each one (using the box prices found for the
   round after it), and
3. fits a straight-line model "worth of the rest of the game = base + the sum
   of a price for each open box" to those results.

The fitted prices are written to ``src/naasii/game_values.py`` so the notebook
can load them instantly. A second pass plays complete games with and without
the prices to see how much they help.

Usage:
    .venv/bin/python scripts/compute_game_values.py prices
    .venv/bin/python scripts/compute_game_values.py games
    .venv/bin/python scripts/compute_game_values.py cards
    .venv/bin/python scripts/compute_game_values.py five
    .venv/bin/python scripts/compute_game_values.py shorter
    .venv/bin/python scripts/compute_game_values.py sample
"""

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402

from naasii.game import (  # noqa: E402
    ROUNDS_BY_PLAYERS,
    Scorecard,
    TurnValues,
    make_chaser_policy,
    play_turn,
)
from naasii.solver import solve_turn  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MODULE_FILE = ROOT / "src" / "naasii" / "game_values.py"
BOXES = [("set", face) for face in range(1, 12)] + [("run", face) for face in range(1, 12)]
FIT_CARDS = 120
CHECK_CARDS = 40
WORKERS = 4


def card_row(card: Scorecard) -> np.ndarray:
    return np.array(
        [
            box in (card.open_sets if kind == "set" else card.open_runs)
            for kind, box in BOXES
        ],
        dtype=float,
    )


def open_boxes(card: Scorecard) -> list[tuple[str, int]]:
    return [box for box, is_open in zip(BOXES, card_row(card)) if is_open]


def turn_values(card: Scorecard, prices: dict | None) -> TurnValues:
    """Turn settings for a card when later rounds price boxes as ``prices``."""
    if prices is None:
        return TurnValues(card)
    cheapest = min(prices[f"{kind}_{box}"] for kind, box in open_boxes(card))
    return TurnValues(
        card,
        bust=1.0 - cheapest,
        no_score=4.0 / 3.0 - cheapest,
        set_prices={face: prices[f"set_{face}"] for face in range(1, 12)},
        run_prices={face: prices[f"run_{face}"] for face in range(1, 12)},
    )


def model_predict(model: dict | None, card: Scorecard) -> float:
    if model is None:
        return 0.0
    return model["base"] + sum(
        model["prices"][f"{kind}_{box}"] for kind, box in open_boxes(card)
    )


def sample_card(start: Scorecard, crossed: int, rng: np.random.Generator) -> Scorecard:
    """A plausible scorecard after ``crossed`` turns of ordinary play."""
    card = start
    if rng.random() < 0.5:
        # Half the sample crosses boxes purely at random, so that every box is
        # open on some cards and crossed on others and its price can be measured.
        boxes = open_boxes(start)
        for pick in rng.choice(len(boxes), size=crossed, replace=False):
            card = card.without(*boxes[int(pick)])
        return card
    for _ in range(crossed):
        policy = make_chaser_policy(stop_at=int(rng.integers(3, 6)))
        result = play_turn(policy, rng, TurnValues(card))
        if result.option is not None and result.option.kind == "set":
            card = card.without_set(result.option.box)
        elif result.option is not None:
            usable = [
                box
                for box in range(result.option.low, result.option.high + 1)
                if box in card.open_runs
            ]
            card = card.without_run(int(rng.choice(usable)))
        else:
            kind, box = open_boxes(card)[int(rng.integers(len(open_boxes(card))))]
            card = card.without(kind, box)
    return card


def solve_card(job):
    card, model = job
    prices = None if model is None else model["prices"]
    value = solve_turn(turn_values(card, prices)).value
    return value + model_predict(model, card)


def fit_model(cards: list[Scorecard], worths: np.ndarray) -> dict:
    design = np.column_stack([np.ones(len(cards)), [card_row(card) for card in cards]])
    solution, *_ = np.linalg.lstsq(design, worths, rcond=None)
    base, prices = float(solution[0]), solution[1:]
    shift = float(prices.min())
    open_count = int(card_row(cards[0]).sum())
    return {
        "base": base + shift * open_count,
        "prices": {
            f"{kind}_{box}": float(price - shift) for (kind, box), price in zip(BOXES, prices)
        },
    }


def starting_card(players: int, keep: dict | None = None) -> Scorecard:
    """The card at the start of the game (boxes pre-crossed for 3+ players)."""
    rounds = ROUNDS_BY_PLAYERS[players]
    if rounds == 11:
        return Scorecard.fresh()
    return Scorecard.from_open(keep["sets"], keep["runs"])


def compute_prices(players: int, keep: dict | None, pool: Pool, seed: int) -> dict:
    rounds = ROUNDS_BY_PLAYERS[players]
    start = starting_card(players, keep)
    rng = np.random.default_rng(seed)
    stages = {}
    model = None
    for rounds_left in range(1, rounds + 1):
        crossed = rounds - rounds_left
        started = time.time()
        if crossed == 0:
            worth = pool.map(solve_card, [(start, model)])[0]
            stages[str(rounds_left)] = {"start_worth": worth}
            print(f"players={players} rounds_left={rounds_left} start worth={worth:.4f}", flush=True)
            break
        cards = [sample_card(start, crossed, rng) for _ in range(FIT_CARDS + CHECK_CARDS)]
        worths = np.array(pool.map(solve_card, [(card, model) for card in cards]))
        new_model = fit_model(cards[:FIT_CARDS], worths[:FIT_CARDS])
        check = np.array([model_predict(new_model, card) for card in cards[FIT_CARDS:]])
        errors = check - worths[FIT_CARDS:]
        stages[str(rounds_left)] = {
            "base": new_model["base"],
            "prices": new_model["prices"],
            "open_boxes": int(card_row(cards[0]).sum()),
            "mean_worth": float(worths.mean()),
            "worth_spread": float(worths.std()),
            "check_rmse": float(np.sqrt(np.mean(errors**2))),
            "check_max_error": float(np.abs(errors).max()),
        }
        model = new_model
        print(
            f"players={players} rounds_left={rounds_left} mean={worths.mean():.3f} "
            f"spread={worths.std():.3f} rmse={stages[str(rounds_left)]['check_rmse']:.3f} "
            f"({time.time() - started:.0f}s)",
            flush=True,
        )
    return {"players": players, "rounds": rounds, "keep": keep, "stages": stages}


def play_game(job):
    """Play one whole solo game; return (points, nizi, busts, no_scores)."""
    players, keep, stages, use_prices, seed = job
    rng = np.random.default_rng(seed)
    rounds = ROUNDS_BY_PLAYERS[players]
    card = starting_card(players, keep)
    points = nizi = busts = no_scores = 0
    for rounds_left in range(rounds, 0, -1):
        after = stages.get(str(rounds_left - 1)) if use_prices else None
        prices = after["prices"] if after else None
        values = turn_values(card, prices)
        result = play_turn(solve_turn(values).policy(), rng, values)
        if result.outcome == "score":
            points += result.points
            card = card.without(result.option.kind, result.option.box)
            continue
        nizi += 3 if result.outcome == "bust" else 4
        busts += result.outcome == "bust"
        no_scores += result.outcome == "no_score"
        boxes = open_boxes(card)
        if prices is None:
            kind, box = boxes[int(rng.integers(len(boxes)))]
        else:
            kind, box = min(boxes, key=lambda b: prices[f"{b[0]}_{b[1]}"])
        card = card.without(kind, box)
    return points, nizi, int(busts), int(no_scores)


NAMED_CARDS = [
    ("Fresh scorecard", range(1, 12), range(1, 12)),
    ("No Set boxes left", [], range(1, 12)),
    ("No Run boxes left", range(1, 12), []),
    ("Only end Run boxes left (1, 2, 10, 11)", range(1, 12), [1, 2, 10, 11]),
    ("Only middle Run boxes left (5, 6, 7)", range(1, 12), [5, 6, 7]),
    ("Only the Run box for 6 left", range(1, 12), [6]),
    ("Only the Run box for 1 left", range(1, 12), [1]),
    ("Three Set boxes and no Run boxes left", [3, 6, 9], []),
]


def compute_named_cards() -> list[dict]:
    """Worth of one turn (this turn only) on a handful of telling scorecards."""
    rows = []
    for name, sets, runs in NAMED_CARDS:
        solution = solve_turn(TurnValues(Scorecard.from_open(sets, runs)), track_outcomes=True)
        rows.append(
            {
                "name": name,
                "open_sets": len(list(sets)),
                "open_runs": len(list(runs)),
                "value": solution.value,
                "expected_points": solution.expected_points,
                "bust": solution.outcomes["bust"],
                "no_score": solution.outcomes["no_score"],
            }
        )
        print(rows[-1], flush=True)
    return rows


def load_raw() -> dict:
    """Results stored so far, so that each command adds to the others."""
    if not MODULE_FILE.exists():
        return {}
    text = MODULE_FILE.read_text()
    return json.loads(text[text.index("r'''") + 4 : text.rindex("'''")])


def save(raw: dict) -> None:
    body = json.dumps(raw, indent=1, sort_keys=True)
    MODULE_FILE.write_text(
        '"""Whole-game results computed offline by scripts/compute_game_values.py.\n\n'
        "Do not edit by hand: rerun the script instead.\n"
        '"""\n\nimport json\n\n'
        f"GAME_VALUES = json.loads(r'''{body}''')\n"
    )


def main() -> None:
    command = sys.argv[1] if len(sys.argv) > 1 else "prices"
    raw = load_raw()
    if command == "cards":
        rows = compute_named_cards()
        raw = load_raw()
        raw["named_cards"] = rows
        save(raw)
        return
    if command == "five":
        # Five players: five rounds, and each player keeps only five Set boxes and
        # five Run boxes. Compare ways of choosing which Run boxes to keep.
        keeps = [
            ("Middle Run boxes 4, 5, 6, 7, 8", [4, 5, 6, 7, 8]),
            ("Spread-out Run boxes 2, 4, 6, 8, 10", [2, 4, 6, 8, 10]),
            ("End Run boxes 1, 2, 3, 10, 11", [1, 2, 3, 10, 11]),
        ]
        results = []
        with Pool(WORKERS) as pool:
            for label, runs in keeps:
                keep = {"sets": [2, 4, 6, 8, 10], "runs": runs}
                table = compute_prices(5, keep, pool, seed=77)
                results.append(
                    {
                        "label": label,
                        "keep": keep,
                        "start_worth": table["stages"]["5"]["start_worth"],
                        "stages": table["stages"],
                    }
                )
        raw = load_raw()
        raw["five_players"] = results
        save(raw)
        return
    if command == "shorter":
        # Three and four players: compare keeping middle Run boxes with keeping
        # the boxes nearest the ends.
        choices = [
            (3, "Middle Run boxes 2 to 9", list(range(1, 9)), list(range(2, 10))),
            (3, "End Run boxes 1 to 4 and 8 to 11", list(range(1, 9)), [1, 2, 3, 4, 8, 9, 10, 11]),
            (4, "Middle Run boxes 3 to 8", list(range(1, 7)), list(range(3, 9))),
            (4, "End Run boxes 1 to 3 and 9 to 11", list(range(1, 7)), [1, 2, 3, 9, 10, 11]),
        ]
        results = []
        with Pool(WORKERS) as pool:
            for players, label, sets, runs in choices:
                keep = {"sets": sets, "runs": runs}
                table = compute_prices(players, keep, pool, seed=31)
                rounds = ROUNDS_BY_PLAYERS[players]
                results.append(
                    {
                        "players": players,
                        "rounds": rounds,
                        "label": label,
                        "keep": keep,
                        "start_worth": table["stages"][str(rounds)]["start_worth"],
                    }
                )
        raw = load_raw()
        raw["shorter_games"] = results
        save(raw)
        return
    if command == "sample":
        # Keep one round's raw sample so the least-squares page can refit it live.
        rng = np.random.default_rng(404)
        cards = [sample_card(Scorecard.fresh(), 10, rng) for _ in range(FIT_CARDS + CHECK_CARDS)]
        with Pool(WORKERS) as pool:
            worths = pool.map(solve_card, [(card, None) for card in cards])
        raw = load_raw()
        raw["last_round_sample"] = {
            "boxes": [f"{kind}_{box}" for kind, box in BOXES],
            "cards": [[int(flag) for flag in card_row(card)] for card in cards],
            "worths": [float(worth) for worth in worths],
            "fit_cards": FIT_CARDS,
        }
        save(raw)
        return
    with Pool(WORKERS) as pool:
        if command == "prices":
            raw["two_players"] = compute_prices(2, None, pool, seed=2024)
            save(raw)
        elif command == "games":
            games = int(sys.argv[2]) if len(sys.argv) > 2 else 200
            table = raw["two_players"]
            for label, use_prices in (("with_prices", True), ("without_prices", False)):
                jobs = [
                    (2, None, table["stages"], use_prices, 5000 + game)
                    for game in range(games)
                ]
                started = time.time()
                results = np.array(pool.map(play_game, jobs, chunksize=1))
                raw.setdefault("games", {})[label] = {
                    "games": games,
                    "points": results[:, 0].tolist(),
                    "nizi": results[:, 1].tolist(),
                    "busts": results[:, 2].tolist(),
                    "no_scores": results[:, 3].tolist(),
                }
                total = results[:, 0] + results[:, 1] / 3
                print(
                    f"{label}: mean total {total.mean():.3f} +/- "
                    f"{total.std() / np.sqrt(games):.3f} ({time.time() - started:.0f}s)",
                    flush=True,
                )
                save(raw)


if __name__ == "__main__":
    main()
