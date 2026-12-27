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
app = marimo.App(width="medium", app_title="Which patterns can you still score?")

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

    from naasii.analysis import (
        box_reach_chances,
        format_dice,
        parse_dice,
        roll_score_distribution,
    )
    from naasii.game import (
        Scorecard,
        scoring_options,
    )
    from naasii.site import (
        nav,
    )


@app.cell(hide_code=True)
def _():
    nav("scorecard")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Which patterns can you still score?

    So far every chapter has asked whether the dice *make* a pattern. In a real game
    there is a second question: are you still **allowed** to score it?

    Each player's scorecard has two columns of eleven boxes, one column for **Sets**
    and one for **Runs**, numbered \(1\) to \(11\). Each turn you may score exactly
    one pattern, and scoring it uses up one box:

    - A **Set** of some number crosses off that number's Set box. A set of five 8s
      crosses off "Set of 8s" and scores 5 points.
    - A **Run** crosses off the Run box of *any one* number in the run. The run
      \(8, 9, 10, 11\) scores 4 points and may cross off the Run box for 8, 9, 10
      or 11, whichever you choose.
    - A crossed-off box can never be used again, so a pattern only counts if it
      still has an open box to go in.
    - A 12 is wild. It must stand in for a number from 1 to 11, which is why there
      are no boxes for 12.

    This chapter builds the scorecard into the model and asks how much it changes
    what a roll is worth.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### What can these dice score right now?

    Try it. Type some white dice, cross off a few boxes, and see which boxes the
    dice could still go in and for how many points.
    """)
    return


@app.cell(hide_code=True)
def _():
    _numbers = [str(_face) for _face in range(1, 12)]
    card_dice_text = mo.ui.text(value="8 8 9 10 11 12", label="White dice (numbers 1-12)")
    card_crossed_sets = mo.ui.multiselect(
        options=_numbers, value=[], label="Set boxes already crossed off"
    )
    card_crossed_runs = mo.ui.multiselect(
        options=_numbers, value=[], label="Run boxes already crossed off"
    )
    mo.vstack([card_dice_text, mo.hstack([card_crossed_sets, card_crossed_runs], justify="start")])
    return card_crossed_runs, card_crossed_sets, card_dice_text


@app.cell(hide_code=True)
def _(card_crossed_runs, card_crossed_sets):
    current_card = Scorecard.from_open(
        [_face for _face in range(1, 12) if str(_face) not in card_crossed_sets.value],
        [_face for _face in range(1, 12) if str(_face) not in card_crossed_runs.value],
    )
    return (current_card,)


@app.cell(hide_code=True)
def _(card_dice_text, current_card):
    def _describe_options():
        try:
            _dice = parse_dice(card_dice_text.value)
        except ValueError as _error:
            return mo.callout(mo.md(str(_error)), kind="warn")
        if not 1 <= len(_dice) <= 9:
            return mo.callout(mo.md("Enter between 1 and 9 white dice."), kind="warn")
        _options = scoring_options(_dice, current_card)
        if not _options:
            return mo.callout(
                mo.md(
                    f"**{format_dice(_dice)}** cannot score on this scorecard. "
                    "There is no set or run of at least three dice with an open box."
                ),
                kind="neutral",
            )
        _best = max(_option.size for _option in _options)
        _rows = [
            {
                "Column": "Set" if _option.kind == "set" else "Run",
                "Box crossed off": _option.box,
                "Pattern": (
                    f"{_option.size} dice counted as {_option.box}s"
                    if _option.kind == "set"
                    else f"run from {_option.low} to {_option.high}"
                ),
                "Points": _option.size,
            }
            for _option in sorted(_options, key=lambda _o: (-_o.size, _o.kind, _o.box))
        ]
        return mo.vstack(
            [
                mo.md(
                    f"**{format_dice(_dice)}** can go in {len(_rows)} open "
                    f"box{'es' if len(_rows) != 1 else ''}. The most it can score is "
                    f"**{_best} points**."
                ),
                mo.ui.table(_rows, selection=None, page_size=12),
            ]
        )

    _describe_options()
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Two things are worth noticing in that table.

    - A long run offers a **choice of boxes** for the same points. Which one to give
      up is a real decision, and we return to it in the last chapter.
    - Wild 12s make every dice group more flexible. Three 12s on their own can be a
      set of any number whose Set box is still open.

    ### How often can one roll score at all?

    A crossed-off box does not change the dice. It changes which outcomes count as
    a success. In the language of probability, the **sample space** (everything the
    dice can do) stays the same, and the **event** "this roll can score" shrinks.

    To put one number on how good a roll is, we use its **expected value**: the
    average result you would get if you could repeat the same roll a very large
    number of times. It is found by multiplying each possible score by its
    probability and adding up:

    \[
    \text{expected points} = \sum_{p} p \times P(\text{best legal score} = p).
    \]

    The chart compares a fresh scorecard with the one you set up above, for a single
    roll of white dice with no Crow dice involved.
    """)
    return


@app.cell(hide_code=True)
def _():
    card_num_dice = mo.ui.slider(3, 9, value=5, label="White dice in the roll", show_value=True)
    card_num_dice
    return (card_num_dice,)


@app.cell(hide_code=True)
def _(card_num_dice, current_card):
    card_dice_count = int(card_num_dice.value)
    fresh_distribution = roll_score_distribution(card_dice_count)
    current_distribution = roll_score_distribution(card_dice_count, current_card)
    _points = np.arange(card_dice_count + 1)
    fresh_expected = float((_points * fresh_distribution).sum())
    current_expected = float((_points * current_distribution).sum())

    card_score_fig, card_score_ax = plt.subplots(figsize=(10, 4.5))
    _width = 0.4
    card_score_ax.bar(
        _points - _width / 2, fresh_distribution, _width, color="tab:gray",
        label=f"Fresh scorecard (expected {fresh_expected:.2f} points)",
    )
    card_score_ax.bar(
        _points + _width / 2, current_distribution, _width, color="tab:blue",
        label=f"Your scorecard (expected {current_expected:.2f} points)",
    )
    card_score_ax.set_xticks(_points)
    card_score_ax.set_xticklabels(["cannot\nscore"] + [str(_p) for _p in _points[1:]])
    card_score_ax.set_xlim(-0.6, card_dice_count + 0.6)
    card_score_ax.set_xlabel("Best legal score from the roll (points)")
    card_score_ax.set_ylabel("Probability")
    card_score_ax.set_title(f"What one roll of {card_dice_count} white dice can score")
    card_score_ax.legend()
    card_score_fig.tight_layout()
    card_score_fig
    return (
        card_dice_count,
        current_distribution,
        current_expected,
        fresh_distribution,
        fresh_expected,
    )


@app.cell(hide_code=True)
def _(
    card_dice_count,
    current_card,
    current_distribution,
    current_expected,
    fresh_distribution,
    fresh_expected,
):
    mo.md(f"""
    With **{card_dice_count} dice** and a fresh scorecard, the roll can score
    **{1 - fresh_distribution[0]:.1%}** of the time and is worth
    **{fresh_expected:.2f} points** on average.

    On your scorecard ({len(current_card.open_sets)} Set boxes and
    {len(current_card.open_runs)} Run boxes open) it can score
    **{1 - current_distribution[0]:.1%}** of the time and is worth
    **{current_expected:.2f} points** on average.

    Try crossing off all eleven Set boxes, then all eleven Run boxes instead.
    Runs carry far more of the value than sets once there are five or more dice.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Are some boxes easier to fill than others?

    Every Set box is equally easy to fill, because the dice treat every number the
    same way. Run boxes are different. The run box for 6 can be crossed off by a run
    that starts anywhere from 4 to 6 (or lower, if it is long enough), but the run
    box for 1 can only be reached by a run that starts at 1.

    The chart shows, for one roll, the chance that the dice could cross off each
    box.
    """)
    return


@app.cell(hide_code=True)
def _(card_dice_count):
    set_reach, run_reach = box_reach_chances(card_dice_count)
    _faces = np.arange(1, 12)

    card_reach_fig, card_reach_ax = plt.subplots(figsize=(10, 4.5))
    _width = 0.4
    card_reach_ax.bar(_faces - _width / 2, set_reach, _width, color="tab:orange", label="Set box")
    card_reach_ax.bar(_faces + _width / 2, run_reach, _width, color="tab:green", label="Run box")
    card_reach_ax.set_xticks(_faces)
    card_reach_ax.set_xlabel("Box number")
    card_reach_ax.set_ylabel("Chance the roll could cross it off")
    card_reach_ax.set_title(
        f"Middle Run boxes are the easiest to fill ({card_dice_count} white dice, one roll)"
    )
    card_reach_ax.legend()
    card_reach_fig.tight_layout()
    card_reach_fig
    return run_reach, set_reach


@app.cell(hide_code=True)
def _(card_dice_count, run_reach, set_reach):
    mo.md(f"""
    With {card_dice_count} dice, a given Set box can be filled
    **{set_reach[0]:.1%}** of the time. The Run box for 6 can be filled
    **{run_reach[5]:.1%}** of the time, while the Run boxes for 1 and 11 can be
    filled only **{run_reach[0]:.1%}** of the time.

    That suggests a rule of thumb for later: when a run gives you a choice of boxes,
    the boxes near the ends are the hardest to fill again, so they may be the
    cheapest ones to give up. The last chapter checks whether that hunch survives a
    full-game calculation.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Naasii bridge

    We can now say exactly which patterns are legal and what a single roll is
    worth on any scorecard. What we have ignored is the reason Naasii is a
    push-your-luck game at all: from the second roll on, black Crow dice are thrown
    with the white ones, and they can take dice away or end the turn. That is the
    next question.
    """)
    return


@app.cell(hide_code=True)
def _():
    nav("scorecard")
    return


if __name__ == "__main__":
    app.run()
