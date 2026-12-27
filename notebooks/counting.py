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
app = marimo.App(width="medium", app_title="What does counting mean in probability?")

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
    )
    from naasii.patterns import (
        enumerate_position_choices,
    )
    from naasii.site import (
        nav,
    )


@app.cell(hide_code=True)
def _():
    nav("counting")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Deep dive: counting with combinations

    This page goes with [When do several d12s make a scoreable set?](sets.html). That
    chapter counts the ways a chosen face can appear on several dice. Here we slow down
    and look at the counting tools behind that formula.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### What does \(\binom{n}{k}\) mean?

    We read \(\binom{n}{k}\) as **"n choose k."** It counts how many ways we can choose
    which \(k\) of the \(n\) dice show the chosen face, without caring about the order
    in which we list those positions.
    """)
    return


@app.cell(hide_code=True)
def _():
    combination_example_num_dice = mo.ui.slider(
        start=3,
        stop=6,
        step=1,
        value=4,
        label="Example number of dice n",
    )
    return (combination_example_num_dice,)


@app.cell(hide_code=True)
def _(combination_example_num_dice):
    _example_num_dice_value = int(combination_example_num_dice.value)
    combination_example_match_count = mo.ui.slider(
        start=0,
        stop=_example_num_dice_value,
        step=1,
        value=min(2, _example_num_dice_value),
        label="Example chosen-face count k",
    )
    return (combination_example_match_count,)


@app.cell(hide_code=True)
def _(combination_example_match_count, combination_example_num_dice):
    mo.vstack(
        [
            mo.md(
                "Use a smaller example first. Each row below names a different set of die positions that could show the chosen face."
            ),
            combination_example_num_dice,
            combination_example_match_count,
        ]
    )
    return


@app.cell(hide_code=True)
def _(combination_example_match_count, combination_example_num_dice):
    _example_num_dice_value = int(combination_example_num_dice.value)
    _example_match_count_value = int(combination_example_match_count.value)
    _position_choices = enumerate_position_choices(
        _example_num_dice_value, _example_match_count_value
    )
    _remaining_dice = _example_num_dice_value - _example_match_count_value
    _completions_per_choice = (SIDES - 1) ** _remaining_dice
    _shortcut_value = math.factorial(_example_num_dice_value) // (
        math.factorial(_example_match_count_value) * math.factorial(_remaining_dice)
    )


    def _format_positions(position_choice: tuple[int, ...]) -> str:
        if not position_choice:
            return "none"
        return ", ".join(str(position) for position in position_choice)


    _position_choice_rows = "\n".join(
        f"| {index} | {_format_positions(position_choice)} |"
        for index, position_choice in enumerate(_position_choices, start=1)
    )

    if _remaining_dice == 0:
        _completion_note = (
            "Here there are no remaining dice, so each row already determines a full "
            "favorable outcome."
        )
    else:
        _completion_note = (
            f"Once one row is fixed, the remaining **{_remaining_dice}** dice can each "
            f"be any of the other 11 faces, so each row can be completed in "
            f"$11^{{{_remaining_dice}}} = {_completions_per_choice:,}$ ways."
        )

    mo.md(
        "\n".join(
            [
                f"For this example, $\\binom{{{_example_num_dice_value}}}{{{_example_match_count_value}}}$ means the number of ways to choose which **{_example_match_count_value}** of the **{_example_num_dice_value}** die positions show the chosen face. We care about **which positions**, not the order in which we name them.",
                "",
                "| Choice | Die positions showing the chosen face |",
                "| ---: | --- |",
                _position_choice_rows,
                "",
                f"There are **{len(_position_choices)}** position choices, so $\\binom{{{_example_num_dice_value}}}{{{_example_match_count_value}}} = {len(_position_choices)}$.",
                "",
                _completion_note,
                "",
                f"A compact shortcut for the same count is $\\binom{{{_example_num_dice_value}}}{{{_example_match_count_value}}} = \\frac{{{_example_num_dice_value}!}}{{{_example_match_count_value}!({_remaining_dice})!}} = {_shortcut_value}$. This shortcut counts the same position choices more efficiently; it is not a new probability rule.",
            ]
        )
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### What does counting mean in probability?

    When all \(12^n\) ordered outcomes of \(n\) fair d12s are equally likely, an event
    probability can be written as

    \[
    P(E) = \frac{\#\text{ favorable outcomes}}{\#\text{ total outcomes}}.
    \]

    For one chosen face and a fixed set size \(k\), the exact-\(k\) event breaks into
    three factors:

    1. Choose which \(k\) of the \(n\) dice show the chosen face:
       \(\binom{n}{k}\).
    2. Make those \(k\) dice land on that face:
       \(\left(\frac{1}{12}\right)^k\).
    3. Make the remaining \(n-k\) dice avoid that face:
       \(\left(\frac{11}{12}\right)^{n-k}\).

    Multiplying those factors gives

    \[
    P(\text{chosen face appears exactly } k \text{ times})
    = \binom{n}{k}\left(\frac{1}{12}\right)^k\left(\frac{11}{12}\right)^{n-k}.
    \]

    If we want "at least \(k\)" instead of "exactly \(k\)," we add the probabilities
    for the exact cases \(k, k+1, \dots, n\).
    """)
    return


@app.cell(hide_code=True)
def _():
    nav("counting")
    return


if __name__ == "__main__":
    app.run()
