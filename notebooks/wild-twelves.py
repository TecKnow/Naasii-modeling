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
app = marimo.App(width="medium", app_title="How do wild 12s change scoreable patterns?")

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
        SIDES,
        TRIAL_STEPS,
        roll_d12s,
        running_event_rate,
    )
    from naasii.patterns import (
        best_wild_run_length,
        best_wild_run_length_from_presence,
        best_wild_set_size,
        largest_run_length_distribution,
        largest_set_size_distribution,
        wild_pattern_summary_counts,
    )
    from naasii.site import (
        nav,
    )


@app.cell(hide_code=True)
def _():
    nav("wild-twelves")
    return


@app.cell
def _():
    mo.md(r"""
    ## How do wild 12s change scoreable patterns?

    Now we add one special rule while keeping the rest of the model simple: if a die
    shows **12**, it is **wild**. In this section, a wild 12 can stand for any value
    from \(1\) to \(11\), but it does **not** count as a literal \(12\). If several
    dice show 12, they are independent wilds and may match the same value or different
    values.

    We are still studying what patterns are available on **one roll**. Questions about
    locking dice, rerolling, or whether a player has already scored a particular set or
    run value come later.
    """)
    return


@app.cell
def _():
    wild_example_records = (
        (
            (5, 5, 12),
            "12 -> 5",
            "3-set of 5s",
            "length 2 at best",
            "Score the 3-set",
        ),
        (
            (4, 6, 12),
            "12 -> 5",
            "2-set at best",
            "3-run: 4, 5, 6",
            "Score the 3-run",
        ),
        (
            (5, 6, 12, 12),
            "12s -> 4 and 7",
            "3-set at best",
            "4-run: 4, 5, 6, 7",
            "Score the 4-run",
        ),
        (
            (2, 7, 12, 12),
            "12s -> 1 and 3",
            "3-set at best",
            "3-run: 1, 2, 3",
            "Tie at 3 points",
        ),
        (
            (2, 8, 12),
            "Any assignment still misses 3+",
            "2-set at best",
            "length 2 at best",
            "No scoreable pattern",
        ),
    )
    wild_example_rows = "\n".join(
        (
            f"| ({', '.join(str(value) for value in _example_roll)}) | "
            f"{_example_assignment} | "
            f"{_example_set_result} | "
            f"{_example_run_result} | "
            f"{_example_best_choice} |"
        )
        for (
            _example_roll,
            _example_assignment,
            _example_set_result,
            _example_run_result,
            _example_best_choice,
        ) in wild_example_records
    )
    wild_example_note = (
        "These examples are chosen to show the main cases. For instance, "
        f"`(5, 5, 12)` makes the best set size **{best_wild_set_size(np.array([5, 5, 12]))}** "
        f"while `(4, 6, 12)` makes the best run length **{best_wild_run_length(np.array([4, 6, 12]))}**."
    )
    mo.md(
        "\n".join(
            [
                "A few examples show how the wild rule changes the best pattern on one roll:",
                "",
                "| Roll | One helpful wild assignment | Best set | Best run | Best scoreable choice |",
                "| --- | --- | --- | --- | --- |",
                wild_example_rows,
                "",
                wild_example_note,
            ]
        )
    )
    return


@app.cell
def _():
    wild_trials = mo.ui.slider(
        steps=TRIAL_STEPS,
        value=20_000,
        label="Wild simulation trials",
    )
    wild_num_dice = mo.ui.slider(
        start=3,
        stop=9,
        step=1,
        value=5,
        label="Number of d12s",
    )
    return wild_num_dice, wild_trials


@app.cell(hide_code=True)
def _(wild_num_dice):
    wild_set_threshold = mo.ui.slider(
        start=3,
        stop=int(wild_num_dice.value),
        step=1,
        value=3,
        label="Set size k",
    )
    return (wild_set_threshold,)


@app.cell
def _(wild_num_dice):
    wild_run_threshold = mo.ui.slider(
        start=3,
        stop=min(int(wild_num_dice.value), SIDES - 1),
        step=1,
        value=3,
        label="Run size k",
    )
    return (wild_run_threshold,)


@app.cell
def _(wild_num_dice, wild_run_threshold, wild_set_threshold, wild_trials):
    mo.vstack(
        [
            mo.md(
                "Use the same roll size and simulation size across all three wild-12 views. The set threshold asks how often a wild roll can make **at least k of a kind**, and the run threshold asks how often it can make **at least k consecutive values**."
            ),
            wild_trials,
            wild_num_dice,
            wild_set_threshold,
            wild_run_threshold,
        ]
    )
    return


@app.cell
def _(wild_num_dice, wild_run_threshold, wild_set_threshold, wild_trials):
    wild_dice_count_value = int(wild_num_dice.value)
    wild_set_size_value = int(wild_set_threshold.value)
    wild_run_size_value = int(wild_run_threshold.value)
    wild_trial_count = int(wild_trials.value)

    wild_rolls = roll_d12s(wild_trial_count, wild_dice_count_value)
    wild_face_count_matrix = (wild_rolls[:, :, None] == np.arange(1, SIDES + 1)).sum(axis=1)
    simulated_largest_wild_set_sizes = (
        wild_face_count_matrix[:, : SIDES - 1].max(axis=1)
        + wild_face_count_matrix[:, SIDES - 1]
    )
    _wild_non_twelve_presence = wild_face_count_matrix[:, : SIDES - 1] > 0
    _wild_counts = wild_face_count_matrix[:, SIDES - 1]
    simulated_largest_wild_run_lengths = np.fromiter(
        (
            best_wild_run_length_from_presence(_presence_row, int(_wild_count))
            for _presence_row, _wild_count in zip(
                _wild_non_twelve_presence,
                _wild_counts,
            )
        ),
        dtype=np.int64,
        count=wild_trial_count,
    )
    simulated_best_wild_scores = np.maximum(
        simulated_largest_wild_set_sizes,
        simulated_largest_wild_run_lengths,
    )
    (
        wild_set_outcome_counts,
        wild_run_outcome_counts,
        wild_best_outcome_counts,
        wild_pattern_compare_counts,
    ) = wild_pattern_summary_counts(wild_dice_count_value)
    wild_total_outcomes = int(SIDES**wild_dice_count_value)
    wild_set_sizes = np.arange(1, wild_dice_count_value + 1, dtype=np.int64)
    wild_run_lengths = np.arange(
        1,
        min(wild_dice_count_value, SIDES - 1) + 1,
        dtype=np.int64,
    )
    wild_best_score_values = np.arange(1, wild_dice_count_value + 1, dtype=np.int64)
    wild_set_exact_probabilities = (
        wild_set_outcome_counts[wild_set_sizes] / wild_total_outcomes
    )
    wild_run_exact_probabilities = (
        wild_run_outcome_counts[wild_run_lengths] / wild_total_outcomes
    )
    wild_best_exact_probabilities = (
        wild_best_outcome_counts[wild_best_score_values] / wild_total_outcomes
    )
    wild_pattern_compare_exact_probabilities = (
        wild_pattern_compare_counts / wild_total_outcomes
    )
    wild_set_simulated_probabilities = (
        np.bincount(
            simulated_largest_wild_set_sizes,
            minlength=wild_dice_count_value + 1,
        )[wild_set_sizes]
        / wild_trial_count
    )
    wild_run_simulated_probabilities = (
        np.bincount(
            simulated_largest_wild_run_lengths,
            minlength=wild_dice_count_value + 1,
        )[wild_run_lengths]
        / wild_trial_count
    )
    wild_best_simulated_probabilities = (
        np.bincount(
            simulated_best_wild_scores,
            minlength=wild_dice_count_value + 1,
        )[wild_best_score_values]
        / wild_trial_count
    )
    wild_set_event_hits = simulated_largest_wild_set_sizes >= wild_set_size_value
    wild_run_event_hits = simulated_largest_wild_run_lengths >= wild_run_size_value
    wild_set_sample_sizes, wild_set_running_rates = running_event_rate(wild_set_event_hits)
    wild_run_sample_sizes, wild_run_running_rates = running_event_rate(wild_run_event_hits)
    wild_pattern_compare_simulated_probabilities = np.array(
        [
            (simulated_largest_wild_set_sizes > simulated_largest_wild_run_lengths).mean(),
            (simulated_largest_wild_run_lengths > simulated_largest_wild_set_sizes).mean(),
            (simulated_largest_wild_set_sizes == simulated_largest_wild_run_lengths).mean(),
        ],
        dtype=float,
    )
    ordinary_set_sizes, ordinary_set_exact_probabilities = largest_set_size_distribution(
        wild_dice_count_value
    )
    ordinary_run_lengths, ordinary_run_exact_probabilities = largest_run_length_distribution(
        wild_dice_count_value
    )
    return (
        ordinary_run_exact_probabilities,
        ordinary_run_lengths,
        ordinary_set_exact_probabilities,
        ordinary_set_sizes,
        simulated_best_wild_scores,
        simulated_largest_wild_run_lengths,
        simulated_largest_wild_set_sizes,
        wild_best_exact_probabilities,
        wild_best_score_values,
        wild_best_simulated_probabilities,
        wild_dice_count_value,
        wild_pattern_compare_exact_probabilities,
        wild_pattern_compare_simulated_probabilities,
        wild_run_exact_probabilities,
        wild_run_lengths,
        wild_run_running_rates,
        wild_run_sample_sizes,
        wild_run_simulated_probabilities,
        wild_run_size_value,
        wild_set_exact_probabilities,
        wild_set_running_rates,
        wild_set_sample_sizes,
        wild_set_simulated_probabilities,
        wild_set_size_value,
        wild_set_sizes,
    )


@app.cell
def _():
    mo.md(r"""
    ### How much do wild 12s help sets?

    Sets are the simpler wild case. Every wild 12 can act like an extra copy of
    whichever non-12 face already gives the largest group.
    """)
    return


@app.cell
def _(
    ordinary_set_exact_probabilities,
    ordinary_set_sizes,
    wild_set_exact_probabilities,
    wild_set_simulated_probabilities,
    wild_set_sizes,
):
    wild_set_dist_fig, wild_set_dist_ax = plt.subplots(figsize=(10, 4.5))
    _wild_set_bar_width = 0.34
    wild_set_dist_ax.bar(
        ordinary_set_sizes - _wild_set_bar_width / 2,
        ordinary_set_exact_probabilities,
        width=_wild_set_bar_width,
        alpha=0.75,
        color="tab:gray",
        label="Ordinary exact probability",
    )
    wild_set_dist_ax.bar(
        wild_set_sizes + _wild_set_bar_width / 2,
        wild_set_exact_probabilities,
        width=_wild_set_bar_width,
        alpha=0.85,
        color="tab:orange",
        label="Wild-12 exact probability",
    )
    wild_set_dist_ax.scatter(
        wild_set_sizes + _wild_set_bar_width / 2,
        wild_set_simulated_probabilities,
        color="black",
        zorder=3,
        label="Wild-12 simulated frequency",
    )
    wild_set_dist_ax.axvline(2.5, color="black", linestyle="--", linewidth=1)
    wild_set_dist_ax.set_title("Wild 12s shift probability toward larger sets")
    wild_set_dist_ax.set_xlabel("Largest attainable set size")
    wild_set_dist_ax.set_ylabel("Probability")
    wild_set_dist_ax.set_xticks(wild_set_sizes)
    wild_set_dist_ax.grid(axis="y", alpha=0.2)
    wild_set_dist_ax.legend()
    wild_set_dist_fig.tight_layout()
    wild_set_dist_fig
    return


@app.cell
def _(
    ordinary_set_exact_probabilities,
    ordinary_set_sizes,
    simulated_largest_wild_set_sizes,
    wild_dice_count_value,
    wild_set_exact_probabilities,
    wild_set_size_value,
    wild_set_sizes,
):
    ordinary_scoreable_set_probability = float(
        ordinary_set_exact_probabilities[ordinary_set_sizes >= 3].sum()
    )
    wild_scoreable_set_probability = float(
        wild_set_exact_probabilities[wild_set_sizes >= 3].sum()
    )
    ordinary_selected_set_probability = float(
        ordinary_set_exact_probabilities[ordinary_set_sizes >= wild_set_size_value].sum()
    )
    wild_selected_set_probability = float(
        wild_set_exact_probabilities[wild_set_sizes >= wild_set_size_value].sum()
    )
    simulated_scoreable_wild_set_probability = float(
        (simulated_largest_wild_set_sizes >= 3).mean()
    )
    simulated_selected_wild_set_probability = float(
        (simulated_largest_wild_set_sizes >= wild_set_size_value).mean()
    )
    mo.md(
        "\n".join(
            [
                f"With **{wild_dice_count_value} d12s**, wild 12s raise the exact chance of **some scoreable set (3+)** from **{ordinary_scoreable_set_probability:.3%}** to **{wild_scoreable_set_probability:.3%}**.",
                "",
                "| Event | Ordinary exact | Wild exact | Wild simulated | Increase from wilds |",
                "| --- | ---: | ---: | ---: | ---: |",
                (
                    f"| Some scoreable set (3+) | {ordinary_scoreable_set_probability:.3%} | "
                    f"{wild_scoreable_set_probability:.3%} | "
                    f"{simulated_scoreable_wild_set_probability:.3%} | "
                    f"{wild_scoreable_set_probability - ordinary_scoreable_set_probability:+.3%} |"
                ),
                (
                    f"| Some set of size {wild_set_size_value}+ | {ordinary_selected_set_probability:.3%} | "
                    f"{wild_selected_set_probability:.3%} | "
                    f"{simulated_selected_wild_set_probability:.3%} | "
                    f"{wild_selected_set_probability - ordinary_selected_set_probability:+.3%} |"
                ),
            ]
        )
    )
    return


@app.cell
def _(
    wild_set_exact_probabilities,
    wild_set_running_rates,
    wild_set_sample_sizes,
    wild_set_size_value,
    wild_set_sizes,
):
    wild_selected_set_exact_probability = float(
        wild_set_exact_probabilities[wild_set_sizes >= wild_set_size_value].sum()
    )
    wild_set_conv_fig, wild_set_conv_ax = plt.subplots(figsize=(10, 4))
    wild_set_conv_ax.plot(
        wild_set_sample_sizes,
        wild_set_running_rates,
        linewidth=2,
        label="Running simulated estimate",
    )
    wild_set_conv_ax.axhline(
        wild_selected_set_exact_probability,
        color="black",
        linestyle="--",
        label="Exact probability",
    )
    wild_set_conv_ax.set_title(
        f"Simulation converges for a wild-assisted set of size {wild_set_size_value}+"
    )
    wild_set_conv_ax.set_xlabel("Number of simulated rolls used")
    wild_set_conv_ax.set_ylabel("Probability")
    wild_set_conv_ax.grid(alpha=0.2)
    wild_set_conv_ax.legend()
    wild_set_conv_fig.tight_layout()
    wild_set_conv_fig
    return


@app.cell
def _():
    mo.md(r"""
    ### How much do wild 12s help runs?

    Runs are subtler. A wild 12 can fill a missing value inside a run, or extend a run
    outward, but only with values from \(1\) through \(11\).
    """)
    return


@app.cell
def _(
    ordinary_run_exact_probabilities,
    ordinary_run_lengths,
    wild_run_exact_probabilities,
    wild_run_lengths,
    wild_run_simulated_probabilities,
):
    wild_run_dist_fig, wild_run_dist_ax = plt.subplots(figsize=(10, 4.5))
    _wild_run_bar_width = 0.34
    wild_run_dist_ax.bar(
        ordinary_run_lengths - _wild_run_bar_width / 2,
        ordinary_run_exact_probabilities,
        width=_wild_run_bar_width,
        alpha=0.75,
        color="tab:gray",
        label="Ordinary exact probability",
    )
    wild_run_dist_ax.bar(
        wild_run_lengths + _wild_run_bar_width / 2,
        wild_run_exact_probabilities,
        width=_wild_run_bar_width,
        alpha=0.85,
        color="tab:green",
        label="Wild-12 exact probability",
    )
    wild_run_dist_ax.scatter(
        wild_run_lengths + _wild_run_bar_width / 2,
        wild_run_simulated_probabilities,
        color="black",
        zorder=3,
        label="Wild-12 simulated frequency",
    )
    wild_run_dist_ax.axvline(2.5, color="black", linestyle="--", linewidth=1)
    wild_run_dist_ax.set_title("Wild 12s make longer runs more attainable")
    wild_run_dist_ax.set_xlabel("Largest attainable run length")
    wild_run_dist_ax.set_ylabel("Probability")
    wild_run_dist_ax.set_xticks(wild_run_lengths)
    wild_run_dist_ax.grid(axis="y", alpha=0.2)
    wild_run_dist_ax.legend()
    wild_run_dist_fig.tight_layout()
    wild_run_dist_fig
    return


@app.cell
def _(
    ordinary_run_exact_probabilities,
    ordinary_run_lengths,
    simulated_largest_wild_run_lengths,
    wild_dice_count_value,
    wild_run_exact_probabilities,
    wild_run_lengths,
    wild_run_size_value,
):
    ordinary_scoreable_run_probability = float(
        ordinary_run_exact_probabilities[ordinary_run_lengths >= 3].sum()
    )
    wild_scoreable_run_probability = float(
        wild_run_exact_probabilities[wild_run_lengths >= 3].sum()
    )
    ordinary_selected_run_probability = float(
        ordinary_run_exact_probabilities[ordinary_run_lengths >= wild_run_size_value].sum()
    )
    wild_selected_run_probability = float(
        wild_run_exact_probabilities[wild_run_lengths >= wild_run_size_value].sum()
    )
    simulated_scoreable_wild_run_probability = float(
        (simulated_largest_wild_run_lengths >= 3).mean()
    )
    simulated_selected_wild_run_probability = float(
        (simulated_largest_wild_run_lengths >= wild_run_size_value).mean()
    )
    mo.md(
        "\n".join(
            [
                f"With **{wild_dice_count_value} d12s**, wild 12s raise the exact chance of **some scoreable run (3+)** from **{ordinary_scoreable_run_probability:.3%}** to **{wild_scoreable_run_probability:.3%}**.",
                "",
                "| Event | Ordinary exact | Wild exact | Wild simulated | Increase from wilds |",
                "| --- | ---: | ---: | ---: | ---: |",
                (
                    f"| Some scoreable run (3+) | {ordinary_scoreable_run_probability:.3%} | "
                    f"{wild_scoreable_run_probability:.3%} | "
                    f"{simulated_scoreable_wild_run_probability:.3%} | "
                    f"{wild_scoreable_run_probability - ordinary_scoreable_run_probability:+.3%} |"
                ),
                (
                    f"| Some run of length {wild_run_size_value}+ | {ordinary_selected_run_probability:.3%} | "
                    f"{wild_selected_run_probability:.3%} | "
                    f"{simulated_selected_wild_run_probability:.3%} | "
                    f"{wild_selected_run_probability - ordinary_selected_run_probability:+.3%} |"
                ),
            ]
        )
    )
    return


@app.cell
def _(
    wild_run_exact_probabilities,
    wild_run_lengths,
    wild_run_running_rates,
    wild_run_sample_sizes,
    wild_run_size_value,
):
    wild_selected_run_exact_probability = float(
        wild_run_exact_probabilities[wild_run_lengths >= wild_run_size_value].sum()
    )
    wild_run_conv_fig, wild_run_conv_ax = plt.subplots(figsize=(10, 4))
    wild_run_conv_ax.plot(
        wild_run_sample_sizes,
        wild_run_running_rates,
        linewidth=2,
        label="Running simulated estimate",
    )
    wild_run_conv_ax.axhline(
        wild_selected_run_exact_probability,
        color="black",
        linestyle="--",
        label="Exact probability",
    )
    wild_run_conv_ax.set_title(
        f"Simulation converges for a wild-assisted run of length {wild_run_size_value}+"
    )
    wild_run_conv_ax.set_xlabel("Number of simulated rolls used")
    wild_run_conv_ax.set_ylabel("Probability")
    wild_run_conv_ax.grid(alpha=0.2)
    wild_run_conv_ax.legend()
    wild_run_conv_fig.tight_layout()
    wild_run_conv_fig
    return


@app.cell
def _():
    mo.md(r"""
    ### Which pattern benefits more on one roll?

    A wild 12 can help both sets and runs, but the player can score only **one**
    element from the roll. So the most useful summary is the best scoreable pattern
    available right now.
    """)
    return


@app.cell
def _(
    wild_best_exact_probabilities,
    wild_best_score_values,
    wild_best_simulated_probabilities,
):
    wild_best_score_mask = wild_best_score_values >= 3
    wild_best_score_fig, wild_best_score_ax = plt.subplots(figsize=(10, 4.5))
    wild_best_score_ax.axvspan(0.5, 2.5, color="tab:gray", alpha=0.08)
    wild_best_score_ax.axvspan(
        2.5,
        wild_best_score_values[-1] + 0.5,
        color="tab:blue",
        alpha=0.06,
    )
    wild_best_score_ax.bar(
        wild_best_score_values[~wild_best_score_mask],
        wild_best_exact_probabilities[~wild_best_score_mask],
        width=0.7,
        color="tab:gray",
        alpha=0.85,
        label="Exact probability (not scoreable)",
    )
    wild_best_score_ax.bar(
        wild_best_score_values[wild_best_score_mask],
        wild_best_exact_probabilities[wild_best_score_mask],
        width=0.7,
        color="tab:blue",
        alpha=0.85,
        label="Exact probability (best scoreable pattern)",
    )
    wild_best_score_ax.scatter(
        wild_best_score_values,
        wild_best_simulated_probabilities,
        color="black",
        zorder=3,
        label="Simulated frequency",
    )
    wild_best_score_ax.axvline(2.5, color="black", linestyle="--", linewidth=1)
    wild_best_score_ax.set_title("Best available score on the roll with wild 12s")
    wild_best_score_ax.set_xlabel("Best available score")
    wild_best_score_ax.set_ylabel("Probability")
    wild_best_score_ax.set_xticks(wild_best_score_values)
    wild_best_score_ax.grid(axis="y", alpha=0.2)
    wild_best_score_ax.legend()
    wild_best_score_fig.tight_layout()
    wild_best_score_fig
    return


@app.cell
def _(
    simulated_best_wild_scores,
    wild_best_exact_probabilities,
    wild_best_score_values,
    wild_dice_count_value,
    wild_pattern_compare_exact_probabilities,
    wild_pattern_compare_simulated_probabilities,
):
    wild_no_scoreable_best_probability = float(
        wild_best_exact_probabilities[wild_best_score_values < 3].sum()
    )
    simulated_no_scoreable_best_probability = float((simulated_best_wild_scores < 3).mean())
    wild_best_score_rows = [
        "| Outcome | Exact probability | Simulated probability | Meaning |",
        "| --- | ---: | ---: | --- |",
        (
            f"| No scoreable pattern | {wild_no_scoreable_best_probability:.3%} | "
            f"{simulated_no_scoreable_best_probability:.3%} | No set or run reaches 3 |"
        ),
    ]
    for _wild_best_score, _wild_exact_probability, _wild_simulated_probability in zip(
        wild_best_score_values[wild_best_score_values >= 3],
        wild_best_exact_probabilities[wild_best_score_values >= 3],
        (
            np.bincount(
                simulated_best_wild_scores,
                minlength=wild_dice_count_value + 1,
            )[wild_best_score_values[wild_best_score_values >= 3]]
            / simulated_best_wild_scores.size
        ),
    ):
        wild_best_score_rows.append(
            f"| Best score = {int(_wild_best_score)} | "
            f"{_wild_exact_probability:.3%} | "
            f"{_wild_simulated_probability:.3%} | "
            f"A {int(_wild_best_score)}-point set or run is available |"
        )

    wild_pattern_balance_rows = [
        "| Comparison | Exact probability | Simulated probability |",
        "| --- | ---: | ---: |",
        (
            f"| Set gives the higher score | {wild_pattern_compare_exact_probabilities[0]:.3%} | "
            f"{wild_pattern_compare_simulated_probabilities[0]:.3%} |"
        ),
        (
            f"| Run gives the higher score | {wild_pattern_compare_exact_probabilities[1]:.3%} | "
            f"{wild_pattern_compare_simulated_probabilities[1]:.3%} |"
        ),
        (
            f"| Set and run tie | {wild_pattern_compare_exact_probabilities[2]:.3%} | "
            f"{wild_pattern_compare_simulated_probabilities[2]:.3%} |"
        ),
    ]
    mo.md(
        "\n".join(
            [
                "Wild 12s matter most when we look at the best pattern available on the whole roll:",
                "",
                *wild_best_score_rows,
                "",
                *wild_pattern_balance_rows,
                "",
                "The tie row includes rolls where both patterns are equally good, including rolls where neither one reaches a scoreable size.",
            ]
        )
    )
    return


@app.cell(hide_code=True)
def _():
    nav("wild-twelves")
    return


if __name__ == "__main__":
    app.run()
