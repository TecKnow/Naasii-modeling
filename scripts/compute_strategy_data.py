"""Precompute the slower strategy summaries shown in the strategy-map notebook.

Following *how* a turn ends under best play takes several times longer than
finding the best play itself, so those results are computed here once and
written to ``src/naasii/strategy_data.py``.

Usage:
    .venv/bin/python scripts/compute_strategy_data.py
"""

import json
from pathlib import Path

from naasii.game import (
    TurnValues,
    cautious_policy,
    greedy_roller_policy,
    make_chaser_policy,
    simulate_turns,
)
from naasii.solver import solve_turn

ROOT = Path(__file__).resolve().parents[1]
MODULE_FILE = ROOT / "src" / "naasii" / "strategy_data.py"
BUST_WORTHS = [1.0, 0.5, 0.0, -0.5, -1.0, -2.0, -3.0]
RULE_TRIALS = 40_000


def main() -> None:
    sweep = []
    for bust in BUST_WORTHS:
        solution = solve_turn(
            TurnValues(bust=bust, no_score=bust + 1.0 / 3.0), track_outcomes=True
        )
        sweep.append(
            {
                "bust_worth": bust,
                "value": solution.value,
                "expected_points": solution.expected_points,
                "outcomes": solution.outcomes,
            }
        )
        print(f"bust worth {bust:+.1f}: value {solution.value:.4f}", flush=True)

    rules_of_thumb = {}
    for name, policy in [
        ("Stop as soon as anything scores", cautious_policy),
        ("Stop at 4 points or more", make_chaser_policy(4)),
        ("Stop at 5 points or more", make_chaser_policy(5)),
        ("Never stop early", greedy_roller_policy),
    ]:
        summary = simulate_turns(policy, RULE_TRIALS, seed=99)
        rules_of_thumb[name] = {
            "trials": RULE_TRIALS,
            "mean_points": summary["mean_points"],
            "mean_value": summary["mean_value"],
            "bust_rate": summary["bust_rate"],
            "no_score_rate": summary["no_score_rate"],
            "mean_rolls": float(summary["rolls"].mean()),
        }
        print(name, rules_of_thumb[name], flush=True)

    body = json.dumps({"sweep": sweep, "rules_of_thumb": rules_of_thumb}, indent=1)
    MODULE_FILE.write_text(
        '"""Strategy summaries computed offline by scripts/compute_strategy_data.py.\n\n'
        "Do not edit by hand: rerun the script instead.\n"
        '"""\n\nimport json\n\n'
        f"STRATEGY_DATA = json.loads(r'''{body}''')\n"
    )


if __name__ == "__main__":
    main()
