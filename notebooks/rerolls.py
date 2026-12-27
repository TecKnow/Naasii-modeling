# /// script
# requires-python = ">=3.14"
# dependencies = [
#     "marimo[recommended]==0.26.1",
#     "matplotlib==3.11.2",
#     "numpy==2.5.5",
#     "scipy==1.18.1",
# ]
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="How do locking and rerolls change a turn?")

with app.setup(hide_code=True):
    # Imports only. The first block loads the shared `naasii` package when the
    # notebook runs in the browser (GitHub Pages); locally it is already installed.
    import sys

    import marimo as mo

    if "pyodide" in sys.modules:  # in the browser: fetch the shared package from the site
        import pathlib

        from pyodide.http import open_url

        _base = mo.notebook_location() / "public" / "naasii"
        _pkg = pathlib.Path("/tmp/naasii_site/naasii")
        _pkg.mkdir(parents=True, exist_ok=True)
        for _name in open_url(str(_base / "MANIFEST.txt")).read().split():
            (_pkg / _name).write_text(open_url(str(_base / _name)).read())
        sys.path.insert(0, str(_pkg.parent))

    import math

    import matplotlib.pyplot as plt
    import numpy as np
    import scipy

    from naasii.dice import (
        ADDED_DICE_PER_ROLL,
        INITIAL_DICE,
        MAX_ROLLS,
        MAX_TURN_DICE,
        TRIAL_STEPS,
    )
    from naasii.policies import (
        sample_policy_histories,
        simulate_policy_trials,
    )
    from naasii.site import (
        nav,
    )


@app.cell(hide_code=True)
def _():
    nav("rerolls")
    return


@app.cell
def _():
    mo.md(r"""
    ## How do locking and rerolls change a turn?

    Up to now, each section has treated a roll as a finished object. A real turn in
    Naasii is more dynamic: the player rolls, locks some dice, rerolls the rest, and
    can stop as soon as a scoreable pattern appears.
    """)
    return


@app.cell
def _():
    mo.md(r"""
    In this section, the wild-12 rule from the previous section stays active, and we
    add the turn structure:

    - A turn lasts at most **four** rolls.
    - Roll 1 starts with **3 dice**.
    - Rolls 2, 3, and 4 each add **2 new dice**.
    - If the player continues, every **unlocked** die is rerolled.
    - After each continued roll, the player must lock **at least one more die**.
    - Locked dice keep their value and can never be unlocked.
    - Locked **12s stay wild**; their exact value is chosen only when the player scores.
    - The player may stop after any roll that already contains a scoreable set or run
      of size **3 or more**.
    - If roll 4 still has no scoreable pattern that the player chooses to bank, the
      turn scores **0**.
    """)
    return


@app.cell
def _():
    mo.md(
        "\n".join(
            [
                "The turn length grows in a fixed pattern:",
                "",
                "| Roll | New dice added | Dice visible after the roll | What happens if the player continues? |",
                "| --- | ---: | ---: | --- |",
                f"| 1 | {INITIAL_DICE} | {INITIAL_DICE} | Lock at least one die, then reroll every unlocked die |",
                f"| 2 | {ADDED_DICE_PER_ROLL} | {INITIAL_DICE + ADDED_DICE_PER_ROLL} | Lock at least one more die, then reroll every unlocked die |",
                f"| 3 | {ADDED_DICE_PER_ROLL} | {INITIAL_DICE + 2 * ADDED_DICE_PER_ROLL} | Lock at least one more die, then reroll every unlocked die |",
                f"| 4 | {ADDED_DICE_PER_ROLL} | {MAX_TURN_DICE} | Stop and score if possible; otherwise the turn ends at 0 |",
            ]
        )
    )
    return


@app.cell
def _():
    reroll_example_rows = [
        "| 1 | 2, 7, 12 | 12 | 2, 7 | No |",
        "| 2 | 12, 4, 7, 9, 10 | 12, 7, 9 | 4, 10 | No |",
        "| 3 | 12, 7, 9, 6, 10, 11, 12 | Stop and score a 6-run: 6, 7, 8, 9, 10, 11 | - | Yes |",
    ]
    mo.md(
        "\n".join(
            [
                "A short worked example makes the reroll flow concrete:",
                "",
                "| Roll | Dice showing | Choice after the roll | Dice rerolled next | Scoreable pattern yet? |",
                "| --- | --- | --- | --- | --- |",
                *reroll_example_rows,
                "",
                "Here the first 12 is locked immediately and stays wild. On roll 3, the player can stop because one wild 12 can fill the missing **8** in the run **6-11**.",
            ]
        )
    )
    return


@app.cell
def _():
    mo.md(r"""
    Once locking decisions matter, there is no single exact probability curve like the
    earlier one-roll sections. Instead, this part of the notebook compares a few
    simple policies and simulates many turns for each one. These policies are
    intentionally stylized; they are tools for learning, not claims about optimal play.
    """)
    return


@app.cell
def _():
    reroll_policy_names = ("set-chasing", "run-chasing", "greedy-best")
    reroll_policy_titles = {
        "set-chasing": "Set-chasing",
        "run-chasing": "Run-chasing",
        "greedy-best": "Greedy-best",
    }
    reroll_policy_options = {
        reroll_policy_titles[_policy_name]: _policy_name
        for _policy_name in reroll_policy_names
    }
    reroll_policy_descriptions = {
        "set-chasing": (
            "Lock dice that support the current best wild-assisted set and stop at the "
            "first 3+ set, even if a run is also available."
        ),
        "run-chasing": (
            "Lock dice that support the current best wild-assisted run and stop at the "
            "first 3+ run, even if a set is also available."
        ),
        "greedy-best": (
            "Compare the current best set and run each roll, follow the larger one, and "
            "break ties toward the policy that would lock more dice, then toward runs."
        ),
    }
    reroll_policy_colors = {
        "set-chasing": "tab:orange",
        "run-chasing": "tab:green",
        "greedy-best": "tab:blue",
    }
    reroll_simulation_seed_map = {
        "set-chasing": 202631,
        "run-chasing": 202632,
        "greedy-best": 202633,
    }
    reroll_sample_seed_map = {
        "set-chasing": 3101,
        "run-chasing": 3102,
        "greedy-best": 3103,
    }
    reroll_sample_count = 6
    return (
        reroll_policy_colors,
        reroll_policy_descriptions,
        reroll_policy_names,
        reroll_policy_options,
        reroll_policy_titles,
        reroll_sample_count,
        reroll_sample_seed_map,
        reroll_simulation_seed_map,
    )


@app.cell
def _(reroll_policy_descriptions, reroll_policy_names, reroll_policy_titles):
    reroll_policy_rows = "\n".join(
        f"| {reroll_policy_titles[_policy_name]} | {reroll_policy_descriptions[_policy_name]} |"
        for _policy_name in reroll_policy_names
    )
    mo.md(
        "\n".join(
            [
                "The notebook compares three simple reroll policies:",
                "",
                "| Policy | Rule used on each roll |",
                "| --- | --- |",
                reroll_policy_rows,
            ]
        )
    )
    return


@app.cell
def _(reroll_policy_options, reroll_sample_count):
    reroll_trials = mo.ui.slider(
        steps=TRIAL_STEPS,
        value=10_000,
        label="Turn simulations",
    )
    reroll_policy_choice = mo.ui.dropdown(
        options=reroll_policy_options,
        value="Greedy-best",
        label="Sample policy",
    )
    reroll_sample_index = mo.ui.slider(
        start=1,
        stop=reroll_sample_count,
        step=1,
        value=1,
        label="Sample turn",
    )
    return reroll_policy_choice, reroll_sample_index, reroll_trials


@app.cell
def _(reroll_policy_choice, reroll_sample_index, reroll_trials):
    mo.vstack(
        [
            mo.md(
                "Use the slider to change how many simulated turns each policy gets. The sample-turn controls below use fixed seeds so the examples stay stable while the larger comparison reruns."
            ),
            reroll_trials,
            reroll_policy_choice,
            reroll_sample_index,
        ]
    )
    return


@app.cell
def _(reroll_trials):
    reroll_trial_count = int(reroll_trials.value)
    return (reroll_trial_count,)


@app.cell
def _(reroll_policy_names, reroll_simulation_seed_map, reroll_trial_count):
    reroll_policy_results = {
        _policy_name: simulate_policy_trials(
            _policy_name,
            num_trials=reroll_trial_count,
            rng_seed=reroll_simulation_seed_map[_policy_name],
        )
        for _policy_name in reroll_policy_names
    }
    return (reroll_policy_results,)


@app.cell
def _(reroll_policy_names, reroll_sample_count, reroll_sample_seed_map):
    reroll_policy_samples = {
        _policy_name: sample_policy_histories(
            _policy_name,
            sample_count=reroll_sample_count,
            rng_seed=reroll_sample_seed_map[_policy_name],
        )
        for _policy_name in reroll_policy_names
    }
    return (reroll_policy_samples,)


@app.cell
def _(
    reroll_policy_colors,
    reroll_policy_names,
    reroll_policy_results,
    reroll_policy_titles,
):
    reroll_outcome_fig, reroll_outcome_ax = plt.subplots(figsize=(10, 4.5))
    reroll_outcome_positions = np.arange(MAX_ROLLS + 1, dtype=float)
    reroll_outcome_bar_width = 0.24
    for _policy_index, _policy_name in enumerate(reroll_policy_names):
        reroll_outcome_ax.bar(
            reroll_outcome_positions
            + (_policy_index - (len(reroll_policy_names) - 1) / 2)
            * reroll_outcome_bar_width,
            reroll_policy_results[_policy_name]["stop_probabilities"],
            width=reroll_outcome_bar_width,
            color=reroll_policy_colors[_policy_name],
            alpha=0.85,
            label=reroll_policy_titles[_policy_name],
        )
    reroll_outcome_ax.set_title("When does each policy stop and bank a score?")
    reroll_outcome_ax.set_xlabel("Turn outcome")
    reroll_outcome_ax.set_ylabel("Probability")
    reroll_outcome_ax.set_xticks(reroll_outcome_positions)
    reroll_outcome_ax.set_xticklabels(
        ["No score", "Roll 1", "Roll 2", "Roll 3", "Roll 4"]
    )
    reroll_outcome_ax.grid(axis="y", alpha=0.2)
    reroll_outcome_ax.legend()
    reroll_outcome_fig.tight_layout()
    reroll_outcome_fig
    return


@app.cell
def _(
    reroll_policy_colors,
    reroll_policy_names,
    reroll_policy_results,
    reroll_policy_titles,
):
    reroll_score_fig, reroll_score_ax = plt.subplots(figsize=(10, 4.5))
    reroll_score_values = np.arange(MAX_TURN_DICE + 1, dtype=float)
    reroll_score_bar_width = 0.24
    for _policy_index, _policy_name in enumerate(reroll_policy_names):
        reroll_score_ax.bar(
            reroll_score_values
            + (_policy_index - (len(reroll_policy_names) - 1) / 2)
            * reroll_score_bar_width,
            reroll_policy_results[_policy_name]["final_score_probabilities"],
            width=reroll_score_bar_width,
            color=reroll_policy_colors[_policy_name],
            alpha=0.85,
            label=reroll_policy_titles[_policy_name],
        )
    reroll_score_ax.set_title("Rerolls change both the chance to score and the final score size")
    reroll_score_ax.set_xlabel("Final score on the turn")
    reroll_score_ax.set_ylabel("Probability")
    reroll_score_ax.set_xticks(reroll_score_values)
    reroll_score_ax.grid(axis="y", alpha=0.2)
    reroll_score_ax.legend()
    reroll_score_fig.tight_layout()
    reroll_score_fig
    return


@app.cell
def _(
    reroll_policy_colors,
    reroll_policy_names,
    reroll_policy_results,
    reroll_policy_titles,
):
    reroll_cumulative_fig, reroll_cumulative_ax = plt.subplots(figsize=(10, 4.2))
    reroll_roll_numbers = np.arange(1, MAX_ROLLS + 1, dtype=np.int64)
    for _policy_name in reroll_policy_names:
        reroll_cumulative_ax.plot(
            reroll_roll_numbers,
            reroll_policy_results[_policy_name]["cumulative_score_probabilities"],
            marker="o",
            linewidth=2,
            color=reroll_policy_colors[_policy_name],
            label=reroll_policy_titles[_policy_name],
        )
    reroll_cumulative_ax.set_title("How quickly does each policy bank a score?")
    reroll_cumulative_ax.set_xlabel("End of roll")
    reroll_cumulative_ax.set_ylabel("Cumulative probability of having scored")
    reroll_cumulative_ax.set_xticks(reroll_roll_numbers)
    reroll_cumulative_ax.set_ylim(0.0, 1.0)
    reroll_cumulative_ax.grid(alpha=0.2)
    reroll_cumulative_ax.legend()
    reroll_cumulative_fig.tight_layout()
    reroll_cumulative_fig
    return


@app.cell
def _(
    reroll_policy_descriptions,
    reroll_policy_names,
    reroll_policy_results,
    reroll_policy_titles,
):
    reroll_summary_rows = [
        "| Policy | Rule | Score rate | Average final score | Average scoring roll | Scoreless turns |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for _policy_name in reroll_policy_names:
        reroll_policy_result = reroll_policy_results[_policy_name]
        reroll_average_stop_roll = reroll_policy_result["average_stop_roll_when_scoring"]
        reroll_average_stop_roll_text = (
            f"{reroll_average_stop_roll:.2f}"
            if not np.isnan(reroll_average_stop_roll)
            else "n/a"
        )
        reroll_summary_rows.append(
            f"| {reroll_policy_titles[_policy_name]} | "
            f"{reroll_policy_descriptions[_policy_name]} | "
            f"{reroll_policy_result['score_rate']:.3%} | "
            f"{reroll_policy_result['average_final_score']:.3f} | "
            f"{reroll_average_stop_roll_text} | "
            f"{reroll_policy_result['scoreless_turn_rate']:.3%} |"
        )
    mo.md("\n".join(reroll_summary_rows))
    return


@app.cell
def _(
    reroll_policy_choice,
    reroll_policy_samples,
    reroll_policy_titles,
    reroll_sample_index,
):
    reroll_selected_policy = reroll_policy_choice.value
    reroll_selected_turn = reroll_policy_samples[reroll_selected_policy][
        int(reroll_sample_index.value) - 1
    ]

    def _reroll_format_values(values: np.ndarray) -> str:
        if values.size == 0:
            return "-"
        return ", ".join(str(int(_value)) for _value in values)

    reroll_history_rows = [
        "| Roll | Dice showing | Best set | Best run | Decision | Locked after the decision | Dice rerolled next |",
        "| --- | --- | ---: | ---: | --- | --- | --- |",
    ]
    for _turn_step in reroll_selected_turn["history"]:
        reroll_history_rows.append(
            f"| {_turn_step['roll_number']} | "
            f"{_reroll_format_values(_turn_step['values'])} | "
            f"{_turn_step['best_set_size']} | "
            f"{_turn_step['best_run_length']} | "
            f"{_turn_step['decision_description']} | "
            f"{_reroll_format_values(_turn_step['values'][_turn_step['locked_after_mask']])} | "
            f"{_reroll_format_values(_turn_step['values'][_turn_step['rerolled_next_mask']])} |"
        )

    if reroll_selected_turn["final_score"] > 0:
        reroll_turn_summary = (
            f"This sample {reroll_policy_titles[reroll_selected_policy]} turn stops on "
            f"roll **{reroll_selected_turn['stop_roll']}** and banks **{reroll_selected_turn['final_score']}** points with a "
            f"**{reroll_selected_turn['score_kind']}**."
        )
    else:
        reroll_turn_summary = (
            f"This sample {reroll_policy_titles[reroll_selected_policy]} turn reaches "
            f"roll **{MAX_ROLLS}** without banking its target pattern, so it scores **0**."
        )

    mo.md(
        "\n".join(
            [
                f"Sample turn {int(reroll_sample_index.value)} for **{reroll_policy_titles[reroll_selected_policy]}**:",
                "",
                *reroll_history_rows,
                "",
                reroll_turn_summary,
            ]
        )
    )
    return


@app.cell
def _():
    mo.md(r"""
    ## After that: Which patterns are still legal to score later in the game?

    The notebook has now moved from one-roll pattern frequencies to full turn-level
    decisions. The next step is not about making patterns, but about **whether the
    player is still allowed to score them** after earlier turns have checked off some
    sets or exhausted some run values. Only after that scoring model is in place does
    it make sense to add Crow dice.
    """)
    return


@app.cell(hide_code=True)
def _():
    nav("rerolls")
    return


if __name__ == "__main__":
    app.run()
