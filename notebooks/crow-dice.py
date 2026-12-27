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
app = marimo.App(width="medium", app_title="What do the Crow dice do to a roll?")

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
        crow_wild_chance,
        die_elimination_chance,
        roll_fates,
        simulate_crow_roll,
        survivor_count_distribution,
    )
    from naasii.game import (
        cautious_policy,
        greedy_roller_policy,
        make_chaser_policy,
        simulate_turns,
    )
    from naasii.site import (
        nav,
    )


@app.cell(hide_code=True)
def _():
    nav("crow-dice")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## What do the Crow dice do to a roll?

    The first roll of a turn is safe: three white Coyote dice and nothing else. Every
    roll after that adds two more white dice **and one more black Crow die**, and
    all the black dice in play are thrown again each time.

    | Roll | White dice added | Black dice thrown |
    |---|---|---|
    | 1 | 3 | 0 |
    | 2 | 2 | 1 |
    | 3 | 2 | 2 |
    | 4 | 2 | 3 |

    A black die can hurt you in two ways.

    - If it shows a number from 1 to 11, every white die **just rolled** that shows
      the same number is **eliminated**. Dice you locked on earlier rolls are safe.
    - If it shows a 12, you **Bust**: the turn ends with no score. The only escape
      is to give up one white 12 (locked or just rolled) for each black 12.

    You also Bust if the Crows eliminate every white die from the roll, because you
    must lock at least one die after each roll and there is nothing left to lock.

    This chapter asks how big each of those dangers is.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### How likely is a black 12?

    One black die shows a 12 with probability \(1/12\). With several black dice the
    question becomes "what is the chance that **at least one** shows a 12?"

    "At least one" questions are easiest to answer backwards. The opposite of "at
    least one 12" is "no 12 at all", and that is easy: each die must avoid the 12,
    with probability \(11/12\), and the dice do not influence each other, so the
    chances multiply. This trick is called the **complement rule**:

    \[
    P(\text{at least one black 12 among } b \text{ dice}) = 1 - \left(\frac{11}{12}\right)^{b}.
    \]
    """)
    return


@app.cell(hide_code=True)
def _():
    _crow_counts = np.arange(1, 4)
    _chances = np.array([crow_wild_chance(int(_b)) for _b in _crow_counts])
    whole_turn_wild_chance = 1 - (11 / 12) ** 6

    crow_wild_fig, crow_wild_ax = plt.subplots(figsize=(10, 3.8))
    _bars = crow_wild_ax.bar(_crow_counts, _chances, color="black", width=0.5)
    crow_wild_ax.bar_label(_bars, labels=[f"{_c:.1%}" for _c in _chances], padding=3)
    crow_wild_ax.set_xticks(_crow_counts)
    crow_wild_ax.set_xticklabels(["Roll 2\n(1 black die)", "Roll 3\n(2 black dice)", "Roll 4\n(3 black dice)"])
    crow_wild_ax.set_ylabel("Chance of at least one black 12")
    crow_wild_ax.set_ylim(0, 0.3)
    crow_wild_ax.set_title("Each later roll is more dangerous than the one before")
    crow_wild_fig.tight_layout()
    crow_wild_fig
    return (whole_turn_wild_chance,)


@app.cell(hide_code=True)
def _(whole_turn_wild_chance):
    mo.md(f"""
    A player who takes all four rolls throws \\(1 + 2 + 3 = 6\\) black dice in total.
    The same rule gives the chance of meeting at least one black 12 somewhere along
    the way: \\(1 - (11/12)^6\\) = **{whole_turn_wild_chance:.1%}**. Without a white
    12 to give up, that many full turns would end in a Bust. This is the main price
    of pushing your luck.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### How many white dice do the Crows take?

    Now the gentler danger. Pick one white die that was just rolled. It is
    eliminated when it shows a number from 1 to 11 **and** at least one black die
    shows that same number:

    \[
    P(\text{this die is eliminated}) = \frac{11}{12} \times \left(1 - \left(\frac{11}{12}\right)^{b}\right).
    \]

    To get the *expected number* of dice lost from a whole roll, we can use one of
    the most useful facts in probability, **linearity of expectation**: the expected
    value of a sum is the sum of the expected values. Give each white die a score of
    1 if it is eliminated and 0 if it survives. The number of dice lost is the sum
    of those scores, so

    \[
    \text{expected dice lost} = k \times P(\text{one die is eliminated})
    \]

    for a roll of \(k\) white dice.

    The surprising part is that this works even though the dice are **not
    independent** here. They all face the same black dice, so if one white die is
    eliminated, another white die showing the same number goes with it. Linearity
    of expectation does not care. Independence matters for the *spread* of the
    results, not for the average, and the chart below shows the difference.
    """)
    return


@app.cell(hide_code=True)
def _():
    crow_white = mo.ui.slider(2, 8, value=5, label="White dice rolled", show_value=True)
    crow_black = mo.ui.slider(1, 3, value=2, label="Black dice rolled", show_value=True)
    crow_trials = mo.ui.slider(
        steps=[100, 1_000, 10_000, 100_000], value=10_000, label="Simulated rolls", show_value=True
    )
    mo.hstack([crow_white, crow_black, crow_trials], justify="start")
    return crow_black, crow_trials, crow_white


@app.cell(hide_code=True)
def _(crow_black, crow_trials, crow_white):
    crow_white_count = int(crow_white.value)
    crow_black_count = int(crow_black.value)
    crow_trial_count = int(crow_trials.value)

    survivor_exact = survivor_count_distribution(crow_white_count, crow_black_count)
    _survivors = simulate_crow_roll(crow_white_count, crow_black_count, crow_trial_count, seed=12)
    survivor_simulated = np.bincount(_survivors, minlength=crow_white_count + 1) / crow_trial_count
    _counts = np.arange(crow_white_count + 1)
    one_die_lost = die_elimination_chance(crow_black_count)
    survivor_independent = scipy.stats.binom.pmf(_counts, crow_white_count, 1 - one_die_lost)
    expected_lost_exact = crow_white_count - float((_counts * survivor_exact).sum())
    expected_lost_simulated = crow_white_count - float(_survivors.mean())

    crow_survivor_fig, crow_survivor_ax = plt.subplots(figsize=(10, 4.5))
    _width = 0.4
    crow_survivor_ax.bar(
        _counts - _width / 2, survivor_simulated, _width, color="tab:gray",
        label=f"Simulation ({crow_trial_count:,} rolls)",
    )
    crow_survivor_ax.bar(_counts + _width / 2, survivor_exact, _width, color="tab:blue", label="Exact")
    crow_survivor_ax.plot(
        _counts, survivor_independent, color="tab:red", marker="o", linestyle="--",
        label="If the dice were independent",
    )
    crow_survivor_ax.set_xticks(_counts)
    crow_survivor_ax.set_xlabel("White dice that survive the Crows")
    crow_survivor_ax.set_ylabel("Probability")
    crow_survivor_ax.set_title(
        f"{crow_white_count} white dice against {crow_black_count} black "
        f"{'die' if crow_black_count == 1 else 'dice'}"
    )
    crow_survivor_ax.legend()
    crow_survivor_fig.tight_layout()
    crow_survivor_fig
    return (
        crow_black_count,
        crow_white_count,
        expected_lost_exact,
        expected_lost_simulated,
        one_die_lost,
        survivor_exact,
    )


@app.cell(hide_code=True)
def _(
    crow_black_count,
    crow_white_count,
    expected_lost_exact,
    expected_lost_simulated,
    one_die_lost,
    survivor_exact,
):
    mo.md(f"""
    Each white die is eliminated with probability **{one_die_lost:.1%}**, so
    linearity of expectation predicts
    {crow_white_count} × {one_die_lost:.4f} = **{crow_white_count * one_die_lost:.3f}**
    dice lost on average. Adding up the exact distribution gives
    **{expected_lost_exact:.3f}**, and the simulation gave
    **{expected_lost_simulated:.3f}**.

    The red dashed line is what the chart would look like if every white die met
    its own private black dice. It has the same average, but it underestimates the
    extremes: with shared black dice, losing nothing is a little more likely and so
    is losing several dice at once. Here the chance that all {crow_white_count}
    dice survive {crow_black_count} black
    {'die' if crow_black_count == 1 else 'dice'} is **{survivor_exact[-1]:.1%}**.

    On average the Crows take well under one die per roll. Elimination is a
    nuisance. The black 12 is the real threat.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### What are the chances a roll ends the turn?

    Putting both dangers together, one roll has three possible fates:

    - **Safe**: at least one white die from the roll survives, and every black 12
      has been paid for with a white 12.
    - **Bust by black 12**: more black 12s than white 12s to give up.
    - **Bust with nothing to lock**: every white die from the roll is gone.

    A white 12 already locked acts as a shield, so the chart shows each roll twice:
    once with no 12 locked and once with one.
    """)
    return


@app.cell(hide_code=True)
def _():
    fate_white = mo.ui.slider(2, 6, value=4, label="White dice rolled", show_value=True)
    fate_white
    return (fate_white,)


@app.cell(hide_code=True)
def _(fate_white):
    fate_white_count = int(fate_white.value)
    fate_rows = [
        (
            _roll,
            _shield,
            roll_fates(fate_white_count, _roll - 1, locked_wilds=_shield),
        )
        for _roll in (2, 3, 4)
        for _shield in (0, 1)
    ]
    _labels = [
        f"Roll {_roll}\n{'one 12 locked' if _shield else 'no 12 locked'}"
        for _roll, _shield, _ in fate_rows
    ]
    _crow = np.array([_fate["crow_wild"] for _, _, _fate in fate_rows])
    _empty = np.array([_fate["nothing_to_lock"] for _, _, _fate in fate_rows])
    _positions = np.arange(len(fate_rows))

    crow_fate_fig, crow_fate_ax = plt.subplots(figsize=(10, 4.5))
    crow_fate_ax.bar(_positions, _crow, color="black", label="Bust by black 12")
    crow_fate_ax.bar(_positions, _empty, bottom=_crow, color="tab:red", label="Bust with nothing to lock")
    for _x, _total in zip(_positions, _crow + _empty):
        crow_fate_ax.text(_x, _total + 0.004, f"{_total:.1%}", ha="center")
    crow_fate_ax.set_xticks(_positions)
    crow_fate_ax.set_xticklabels(_labels)
    crow_fate_ax.set_ylabel("Chance the roll ends the turn in a Bust")
    crow_fate_ax.set_ylim(0, 0.3)
    crow_fate_ax.set_title(f"Bust risk of a single roll of {fate_white_count} white dice")
    crow_fate_ax.legend()
    crow_fate_fig.tight_layout()
    crow_fate_fig
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    A locked 12 cuts the risk of the next roll to a fraction of what it was. That
    makes a white 12 valuable twice over: it is a wild card for your pattern and an
    insurance policy against the Crows. Rolling more white dice also helps, because
    it is harder to lose all of them and more likely that one of them is a 12.

    ### How risky is a whole turn?

    Risk per roll is only half the story. A player chooses how many rolls to take.
    To see the trade-off, here are four simple rules of thumb, each played for
    several thousand simulated turns on a fresh scorecard. All of them lock the dice
    that belong to their best pattern so far; they differ only in when they stop.

    Following a fixed rule turns a turn into a **Markov chain**: a sequence of
    random steps where what happens next depends only on the current position (the
    dice locked and the roll number), not on how you got there.
    """)
    return


@app.cell(hide_code=True)
def _():
    crow_policy_trials = mo.ui.slider(
        steps=[500, 2_000, 5_000], value=2_000, label="Simulated turns per rule", show_value=True
    )
    crow_policy_trials
    return (crow_policy_trials,)


@app.cell(hide_code=True)
def _(crow_policy_trials):
    _rules_of_thumb = [
        ("Stop as soon as anything scores", cautious_policy),
        ("Stop at 4 points or more", make_chaser_policy(4)),
        ("Stop at 5 points or more", make_chaser_policy(5)),
        ("Never stop early", greedy_roller_policy),
    ]
    rule_summaries = [
        (_name, simulate_turns(_policy, int(crow_policy_trials.value), seed=7))
        for _name, _policy in _rules_of_thumb
    ]
    mo.ui.table(
        [
            {
                "Rule of thumb": _name,
                "Average points": round(_summary["mean_points"], 2),
                "Bust": f"{_summary['bust_rate']:.1%}",
                "Four rolls, no score": f"{_summary['no_score_rate']:.1%}",
                "Average rolls taken": round(float(_summary["rolls"].mean()), 2),
            }
            for _name, _summary in rule_summaries
        ],
        selection=None,
    )
    return (rule_summaries,)


@app.cell(hide_code=True)
def _(rule_summaries):
    _cautious = rule_summaries[0][1]
    _bold = rule_summaries[-1][1]
    mo.md(f"""
    The cautious rule Busts least (**{_cautious['bust_rate']:.1%}**) but also scores
    least (**{_cautious['mean_points']:.2f}** points a turn). Never stopping early
    Busts about **{_bold['bust_rate']:.1%}** of the time and still scores more on
    average (**{_bold['mean_points']:.2f}** points), because the turns that survive
    end with many more dice.

    These are simulations, so the numbers wobble a little from run to run. Raise the
    number of turns to steady them.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Naasii bridge

    We now know what the Crow dice cost per roll, and we have seen that different
    stopping rules trade safety for points. But each of those rules was a guess.
    Is there a *best* way to play a turn, and how much better is it than a sensible
    rule of thumb? Answering that means comparing every choice at every position,
    which is the next chapter.
    """)
    return


@app.cell(hide_code=True)
def _():
    nav("crow-dice")
    return


if __name__ == "__main__":
    app.run()
