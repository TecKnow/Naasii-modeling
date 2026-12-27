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
app = marimo.App(width="medium", app_title="When do several d12s make a scoreable set?")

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
        exact_any_face_match_probability,
        exact_any_set_probability,
        largest_set_size_distribution,
        particular_face_count_distribution,
    )
    from naasii.site import (
        nav,
    )


@app.cell(hide_code=True)
def _():
    nav("sets")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## When do several d12s make a scoreable set?

    In Naasii, a set becomes scoreable at three of a kind. Larger sets are better
    because a set is worth its size: a 3-set is worth 3 points, a 4-set is worth 4
    points, and so on.

    That makes sets a natural place to introduce **counting** in probability. We first
    ask about one chosen face, such as "How likely is it that 7 appears at least three
    times?" Then we generalize to the harder question "How likely is it that some face
    appears at least three times?"
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **Deep dive:** [What does counting mean in probability?](counting.html) explains what
    \(\binom{n}{k}\) ("n choose k") means and where the formula used below comes from:

    \[
    P(\text{chosen face appears exactly } k \text{ times})
    = \binom{n}{k}\left(\frac{1}{12}\right)^k\left(\frac{11}{12}\right)^{n-k}.
    \]
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### How likely is one particular set?
    """)
    return


@app.cell(hide_code=True)
def _():
    set_trials = mo.ui.slider(
        steps=TRIAL_STEPS,
        value=20_000,
        label="Set simulation trials",
    )
    set_num_dice = mo.ui.slider(
        start=3,
        stop=9,
        step=1,
        value=5,
        label="Number of d12s",
    )
    set_target_face = mo.ui.slider(
        start=1,
        stop=SIDES,
        step=1,
        value=7,
        label="Chosen face",
    )
    set_match_mode = mo.ui.dropdown(
        options={
            "At least k copies": "at_least",
            "Exactly k copies": "exactly",
        },
        value="At least k copies",
        label="Chosen-face event",
    )
    return set_match_mode, set_num_dice, set_target_face, set_trials


@app.cell(hide_code=True)
def _(set_num_dice):
    scoreable_set_size = mo.ui.slider(
        start=3,
        stop=int(set_num_dice.value),
        step=1,
        value=3,
        label="Set size k",
    )
    return (scoreable_set_size,)


@app.cell(hide_code=True)
def _(
    scoreable_set_size,
    set_match_mode,
    set_num_dice,
    set_target_face,
    set_trials,
):
    mo.vstack(
        [
            mo.md(
                "Use these controls to compare one chosen face with the event that some face forms a set. A 3-set is the first scoreable set in Naasii; larger sets are rarer, but they are worth more because a set scores its size."
            ),
            set_trials,
            set_num_dice,
            scoreable_set_size,
            set_target_face,
            set_match_mode,
        ]
    )
    return


@app.cell(hide_code=True)
def _(
    scoreable_set_size,
    set_match_mode,
    set_num_dice,
    set_target_face,
    set_trials,
):
    set_dice_count_value = int(set_num_dice.value)
    set_size_value = int(scoreable_set_size.value)
    set_target_face_value = int(set_target_face.value)
    set_trial_count = int(set_trials.value)
    set_match_mode_value = str(set_match_mode.value)
    set_match_mode_text = "at least" if set_match_mode_value == "at_least" else "exactly"

    set_rolls = roll_d12s(set_trial_count, set_dice_count_value)
    chosen_face_count_values, chosen_face_exact_probabilities = (
        particular_face_count_distribution(set_dice_count_value)
    )
    chosen_face_outcome_counts = np.array(
        [
            math.comb(set_dice_count_value, int(count))
            * (SIDES - 1) ** (set_dice_count_value - int(count))
            for count in chosen_face_count_values
        ],
        dtype=np.int64,
    )
    chosen_face_counts = np.count_nonzero(set_rolls == set_target_face_value, axis=1)
    chosen_face_simulated_probabilities = (
        np.bincount(chosen_face_counts, minlength=set_dice_count_value + 1)
        / set_trial_count
    )

    if set_match_mode_value == "exactly":
        chosen_face_event_mask = chosen_face_count_values == set_size_value
        chosen_face_count_formula = (
            rf"\binom{{{set_dice_count_value}}}{{{set_size_value}}}"
            rf" 11^{{{set_dice_count_value - set_size_value}}}"
        )
        chosen_face_probability_formula = (
            rf"\binom{{{set_dice_count_value}}}{{{set_size_value}}}"
            rf"\left(\frac{{1}}{{12}}\right)^{{{set_size_value}}}"
            rf"\left(\frac{{11}}{{12}}\right)^{{{set_dice_count_value - set_size_value}}}"
        )
    else:
        chosen_face_event_mask = chosen_face_count_values >= set_size_value
        chosen_face_count_formula = (
            rf"\sum_{{j={set_size_value}}}^{{{set_dice_count_value}}}"
            rf"\binom{{{set_dice_count_value}}}{{j}} 11^{{{set_dice_count_value}-j}}"
        )
        chosen_face_probability_formula = (
            rf"\sum_{{j={set_size_value}}}^{{{set_dice_count_value}}}"
            rf"\binom{{{set_dice_count_value}}}{{j}}"
            rf"\left(\frac{{1}}{{12}}\right)^{{j}}"
            rf"\left(\frac{{11}}{{12}}\right)^{{{set_dice_count_value}-j}}"
        )

    chosen_face_exact_probability = float(
        chosen_face_exact_probabilities[chosen_face_event_mask].sum()
    )
    chosen_face_simulated_probability = float(
        chosen_face_simulated_probabilities[chosen_face_event_mask].sum()
    )
    chosen_face_favorable_outcomes = int(
        chosen_face_outcome_counts[chosen_face_event_mask].sum()
    )
    chosen_face_event_label = (
        f"Face {set_target_face_value} appears {set_match_mode_text} {set_size_value} times"
    )
    total_ordered_outcomes = int(SIDES**set_dice_count_value)
    return (
        chosen_face_count_formula,
        chosen_face_count_values,
        chosen_face_event_label,
        chosen_face_event_mask,
        chosen_face_exact_probabilities,
        chosen_face_exact_probability,
        chosen_face_favorable_outcomes,
        chosen_face_probability_formula,
        chosen_face_simulated_probabilities,
        chosen_face_simulated_probability,
        set_dice_count_value,
        set_match_mode_text,
        set_match_mode_value,
        set_rolls,
        set_size_value,
        set_target_face_value,
        set_trial_count,
        total_ordered_outcomes,
    )


@app.cell(hide_code=True)
def _(
    chosen_face_exact_probability,
    set_dice_count_value,
    set_match_mode_text,
    set_match_mode_value,
    set_rolls,
    set_size_value,
):
    set_face_count_matrix = (set_rolls[:, :, None] == np.arange(1, SIDES + 1)).sum(axis=1)
    simulated_largest_set_sizes = set_face_count_matrix.max(axis=1)
    largest_set_sizes, largest_set_exact_probabilities = largest_set_size_distribution(
        set_dice_count_value
    )
    largest_set_simulated_probabilities = (
        np.bincount(simulated_largest_set_sizes, minlength=set_dice_count_value + 1)[
            largest_set_sizes
        ]
        / set_rolls.shape[0]
    )

    if set_match_mode_value == "exactly":
        any_face_event_hits = (set_face_count_matrix == set_size_value).any(axis=1)
    else:
        any_face_event_hits = simulated_largest_set_sizes >= set_size_value

    any_face_event_label = f"Some face appears {set_match_mode_text} {set_size_value} times"
    any_face_exact_probability = exact_any_face_match_probability(
        set_dice_count_value,
        set_size_value,
        match_mode=set_match_mode_value,
    )
    any_face_naive_probability = float(SIDES * chosen_face_exact_probability)
    any_face_overlap_gap = float(any_face_naive_probability - any_face_exact_probability)
    any_face_simulated_probability = float(any_face_event_hits.mean())
    any_face_sample_sizes, any_face_running_rates = running_event_rate(any_face_event_hits)

    exact_scoreable_set_probability = exact_any_set_probability(
        set_dice_count_value, min_size=3
    )
    exact_selected_threshold_probability = exact_any_set_probability(
        set_dice_count_value, min_size=set_size_value
    )
    simulated_scoreable_set_probability = float((simulated_largest_set_sizes >= 3).mean())
    simulated_selected_threshold_probability = float(
        (simulated_largest_set_sizes >= set_size_value).mean()
    )
    return (
        any_face_event_label,
        any_face_exact_probability,
        any_face_naive_probability,
        any_face_overlap_gap,
        any_face_running_rates,
        any_face_sample_sizes,
        any_face_simulated_probability,
        exact_scoreable_set_probability,
        exact_selected_threshold_probability,
        largest_set_exact_probabilities,
        largest_set_simulated_probabilities,
        largest_set_sizes,
        simulated_scoreable_set_probability,
        simulated_selected_threshold_probability,
    )


@app.cell(hide_code=True)
def _(
    chosen_face_count_values,
    chosen_face_event_label,
    chosen_face_event_mask,
    chosen_face_exact_probabilities,
    chosen_face_simulated_probabilities,
    set_dice_count_value,
    set_target_face_value,
):
    chosen_set_fig, chosen_set_ax = plt.subplots(figsize=(10, 4.5))
    chosen_set_ax.bar(
        chosen_face_count_values,
        chosen_face_exact_probabilities,
        width=0.7,
        alpha=0.75,
        color="tab:blue",
        label="Exact probability",
    )
    chosen_set_ax.bar(
        chosen_face_count_values[chosen_face_event_mask],
        chosen_face_exact_probabilities[chosen_face_event_mask],
        width=0.7,
        color="tab:orange",
        label=chosen_face_event_label,
    )
    chosen_set_ax.scatter(
        chosen_face_count_values,
        chosen_face_simulated_probabilities,
        color="black",
        zorder=3,
        label="Simulated frequency",
    )
    chosen_set_ax.set_title(
        f"How many times does face {set_target_face_value} appear among {set_dice_count_value} d12s?"
    )
    chosen_set_ax.set_xlabel(f"Copies of face {set_target_face_value}")
    chosen_set_ax.set_ylabel("Probability")
    chosen_set_ax.set_xticks(chosen_face_count_values)
    chosen_set_ax.grid(axis="y", alpha=0.2)
    chosen_set_ax.legend()
    chosen_set_fig.tight_layout()
    chosen_set_fig
    return


@app.cell(hide_code=True)
def _(
    chosen_face_count_formula,
    chosen_face_event_label,
    chosen_face_exact_probability,
    chosen_face_favorable_outcomes,
    chosen_face_probability_formula,
    chosen_face_simulated_probability,
    set_trial_count,
    total_ordered_outcomes,
):
    mo.md(
        "\n".join(
            [
                f"Counting the event **{chosen_face_event_label.lower()}**:",
                "",
                "| Quantity | Value |",
                "| --- | ---: |",
                f"| Total ordered outcomes | $12^n = {total_ordered_outcomes:,}$ |",
                f"| Favorable ordered outcomes | ${chosen_face_count_formula} = {chosen_face_favorable_outcomes:,}$ |",
                f"| Exact probability formula | ${chosen_face_probability_formula}$ |",
                f"| Exact probability | **{chosen_face_exact_probability:.3%}** |",
                f"| Simulated estimate from {set_trial_count:,} rolls | **{chosen_face_simulated_probability:.3%}** |",
            ]
        )
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Why can't we just multiply by 12?

    To generalize from one chosen face to "some face," the first instinct is often to
    multiply by \(12\). That is a useful starting point, but it only works when the
    face-specific events are disjoint.

    Once a roll can satisfy the event for more than one face at the same time, simple
    multiplication overcounts. The exact calculation has to count face-frequency
    patterns instead: for each vector \((c_1, \dots, c_{12})\) with
    \(c_1 + \cdots + c_{12} = n\), the ordered outcomes contribute

    \[
    \frac{n!}{c_1!c_2!\cdots c_{12}!}
    \]

    sequences, and we keep only the vectors that make the event true.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### How likely is any face to make the set?
    """)
    return


@app.cell(hide_code=True)
def _(
    any_face_event_label,
    any_face_exact_probability,
    any_face_naive_probability,
    any_face_overlap_gap,
    any_face_simulated_probability,
    chosen_face_event_label,
):
    overcount_note = (
        "For this selection, multiplying by 12 happens to be exact because the 12 "
        "face-specific events are disjoint."
    )
    if not np.isclose(any_face_overlap_gap, 0.0):
        overcount_note = (
            "Here multiplying by 12 overcounts because one roll can make more than one "
            "face-specific event true at once."
        )

    mo.md(
        "\n".join(
            [
                f"Comparing **{chosen_face_event_label.lower()}** with **{any_face_event_label.lower()}**:",
                "",
                "| Quantity | Value |",
                "| --- | ---: |",
                f"| Naive multiplier $12 \\times P(\\text{{chosen face event}})$ | **{any_face_naive_probability:.3%}** |",
                f"| Exact probability of {any_face_event_label.lower()} | **{any_face_exact_probability:.3%}** |",
                f"| Simulated estimate of {any_face_event_label.lower()} | **{any_face_simulated_probability:.3%}** |",
                f"| Overcount gap | **{any_face_overlap_gap:.3%}** |",
                "",
                overcount_note,
            ]
        )
    )
    return


@app.cell(hide_code=True)
def _(
    any_face_event_label,
    any_face_exact_probability,
    any_face_running_rates,
    any_face_sample_sizes,
):
    any_set_conv_fig, any_set_conv_ax = plt.subplots(figsize=(10, 4))
    any_set_conv_ax.plot(
        any_face_sample_sizes,
        any_face_running_rates,
        linewidth=2,
        label="Running simulated estimate",
    )
    any_set_conv_ax.axhline(
        any_face_exact_probability,
        color="black",
        linestyle="--",
        label="Exact probability",
    )
    any_set_conv_ax.set_title(f"Simulation converges for {any_face_event_label.lower()}")
    any_set_conv_ax.set_xlabel("Number of simulated rolls used")
    any_set_conv_ax.set_ylabel("Probability")
    any_set_conv_ax.grid(alpha=0.2)
    any_set_conv_ax.legend()
    any_set_conv_fig.tight_layout()
    any_set_conv_fig
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### How often do we make a 3-set, 4-set, or better?

    For Naasii, the key scoring summary is the size of the largest set on the roll. A
    largest set of size \(1\) or \(2\) is not scoreable. A largest set of size \(3\) is
    the first scoreable case, and larger values mean rarer but better-scoring sets.
    """)
    return


@app.cell(hide_code=True)
def _(
    largest_set_exact_probabilities,
    largest_set_simulated_probabilities,
    largest_set_sizes,
):
    scoreable_mask = largest_set_sizes >= 3
    largest_set_fig, largest_set_ax = plt.subplots(figsize=(10, 4.5))
    largest_set_ax.axvspan(0.5, 2.5, color="tab:gray", alpha=0.08)
    largest_set_ax.axvspan(2.5, largest_set_sizes[-1] + 0.5, color="tab:orange", alpha=0.06)
    largest_set_ax.bar(
        largest_set_sizes[~scoreable_mask],
        largest_set_exact_probabilities[~scoreable_mask],
        width=0.7,
        color="tab:gray",
        alpha=0.85,
        label="Exact probability (not scoreable)",
    )
    largest_set_ax.bar(
        largest_set_sizes[scoreable_mask],
        largest_set_exact_probabilities[scoreable_mask],
        width=0.7,
        color="tab:orange",
        alpha=0.85,
        label="Exact probability (scoreable)",
    )
    largest_set_ax.scatter(
        largest_set_sizes,
        largest_set_simulated_probabilities,
        color="black",
        zorder=3,
        label="Simulated frequency",
    )
    largest_set_ax.axvline(2.5, color="black", linestyle="--", linewidth=1)
    largest_set_ax.set_title("Distribution of the largest set size on the roll")
    largest_set_ax.set_xlabel("Largest set size")
    largest_set_ax.set_ylabel("Probability")
    largest_set_ax.set_xticks(largest_set_sizes)
    largest_set_ax.grid(axis="y", alpha=0.2)
    largest_set_ax.legend()
    largest_set_fig.tight_layout()
    largest_set_fig
    return


@app.cell(hide_code=True)
def _(
    exact_scoreable_set_probability,
    exact_selected_threshold_probability,
    largest_set_exact_probabilities,
    largest_set_simulated_probabilities,
    largest_set_sizes,
    set_dice_count_value,
    set_size_value,
    simulated_scoreable_set_probability,
    simulated_selected_threshold_probability,
):
    no_scoreable_exact_probability = float(
        largest_set_exact_probabilities[largest_set_sizes < 3].sum()
    )
    no_scoreable_simulated_probability = float(
        largest_set_simulated_probabilities[largest_set_sizes < 3].sum()
    )
    score_rows = [
        "| Outcome | Exact probability | Simulated probability | Naasii meaning |",
        "| --- | ---: | ---: | --- |",
        (
            f"| No scoreable set (largest set at most 2) | "
            f"{no_scoreable_exact_probability:.3%} | "
            f"{no_scoreable_simulated_probability:.3%} | "
            "No set score |"
        ),
    ]
    for largest_size, exact_probability, simulated_probability in zip(
        largest_set_sizes[largest_set_sizes >= 3],
        largest_set_exact_probabilities[largest_set_sizes >= 3],
        largest_set_simulated_probabilities[largest_set_sizes >= 3],
    ):
        score_rows.append(
            f"| Largest set = {int(largest_size)} | "
            f"{exact_probability:.3%} | "
            f"{simulated_probability:.3%} | "
            f"{int(largest_size)}-point set |"
        )

    mo.md(
        "\n".join(
            [
                f"With **{set_dice_count_value} d12s**, the exact probability of **some scoreable set (3+)** is **{exact_scoreable_set_probability:.3%}** and the simulated estimate is **{simulated_scoreable_set_probability:.3%}**.",
                f"If you raise the threshold to **{set_size_value}+**, the exact probability becomes **{exact_selected_threshold_probability:.3%}** and the simulated estimate is **{simulated_selected_threshold_probability:.3%}**.",
                "",
                *score_rows,
            ]
        )
    )
    return


@app.cell(hide_code=True)
def _(
    exact_scoreable_set_probability,
    exact_selected_threshold_probability,
    set_dice_count_value,
    set_size_value,
):
    threshold_sentence = ""
    if set_size_value > 3:
        threshold_sentence = (
            f" Requiring at least **{set_size_value}** of a kind cuts that probability "
            f"to **{exact_selected_threshold_probability:.3%}**."
        )

    mo.md(
        f"""
        For **{set_dice_count_value} fair d12s**, a scoreable set appears on about
        **{exact_scoreable_set_probability:.3%}** of rolls.{threshold_sentence}

        The graph and table above show the main Naasii lesson: three of a kind is the
        entry point for scoring, but larger sets are much rarer even though they are
        worth more points.

        Sets are only half of the scoring story. The next question is how often several
        d12s make a run of consecutive values.
        """
    )
    return


@app.cell(hide_code=True)
def _():
    nav("sets")
    return


if __name__ == "__main__":
    app.run()
