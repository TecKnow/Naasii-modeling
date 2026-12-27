# /// script
# requires-python = ">=3.14"
# dependencies = [
#     "marimo[recommended]==0.26.1",
#     "matplotlib==3.11.2",
#     "numpy==2.5.5",
# ]
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="What is the best way to play a turn?")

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

    from naasii.analysis import (
        decision_log,
        first_roll_table,
        format_dice,
        last_roll_outcomes,
        parse_dice,
        stop_rate_table,
    )
    from naasii.game import (
        Scorecard,
        TurnValues,
        sorted_dice,
    )
    from naasii.site import (
        nav,
    )
    from naasii.solver import (
        solve_turn,
    )
    from naasii.strategy_data import (
        STRATEGY_DATA,
    )


@app.cell(hide_code=True)
def _():
    nav("strategy-map")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## What is the best way to play a turn?

    The last chapter compared a few rules of thumb. This one finds the play that no
    rule can beat, and turns it into a map you can consult for any position.

    First, three ideas in plain language.

    - A **position** is everything that matters about where you are in the turn:
      which roll you are on, which dice are locked, and which dice you just rolled.
      Statisticians call this the **state**.
    - A **choice** is what you do there: stop and score, or lock some of the dice
      you just rolled and roll again. This is called an **action**.
    - A **strategy** (or **policy**) is a complete plan: one choice for every
      position you could ever reach.

    With a fixed strategy, a turn is a **Markov chain**, as we saw: the dice move you
    from position to position and you have no decisions left to make. When you are
    still choosing the strategy, the same picture with a decision at every step is
    called a **Markov decision process**. The deep dive
    [How does a strategy become a Markov chain?](markov-chains.html) builds both, in
    full, for a pocket-sized version of the game.

    "Best" needs a yardstick. We use **expected value** again: the best strategy is
    the one whose average result, over a very large number of turns, is highest.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### What is each ending worth?

    A turn can end in three ways, and to compare them we must put them on one
    scale.

    - **Score**: worth the points scored.
    - **Bust**: no points, but you collect 3 Nizi, and 3 Nizi are worth 1 point at
      the end of the game. You must also cross off a box of your choice.
    - **Four rolls and still nothing to score**: like a Bust, but 4 Nizi.

    So a Bust is worth about **+1 point**, minus whatever you think the lost box
    costs you. The last chapter shows that a box is usually worth very little, so
    +1 is the default here. Move the slider down to play as if Busting hurts more.

    You can also cross off boxes to see how the map changes late in a game.
    """)
    return


@app.cell(hide_code=True)
def _():
    _numbers = [str(_face) for _face in range(1, 12)]
    strategy_bust_worth = mo.ui.slider(
        -3.0, 1.0, step=0.5, value=1.0, label="What a Bust is worth (points)", show_value=True
    )
    strategy_crossed_sets = mo.ui.multiselect(
        options=_numbers, value=[], label="Set boxes already crossed off"
    )
    strategy_crossed_runs = mo.ui.multiselect(
        options=_numbers, value=[], label="Run boxes already crossed off"
    )
    mo.vstack(
        [
            strategy_bust_worth,
            mo.hstack([strategy_crossed_sets, strategy_crossed_runs], justify="start"),
        ]
    )
    return strategy_bust_worth, strategy_crossed_runs, strategy_crossed_sets


@app.cell(hide_code=True)
def _(strategy_bust_worth, strategy_crossed_runs, strategy_crossed_sets):
    strategy_values = TurnValues(
        Scorecard.from_open(
            [_f for _f in range(1, 12) if str(_f) not in strategy_crossed_sets.value],
            [_f for _f in range(1, 12) if str(_f) not in strategy_crossed_runs.value],
        ),
        bust=float(strategy_bust_worth.value),
        no_score=float(strategy_bust_worth.value) + 1 / 3,
    )
    with mo.status.spinner(title="Working out the best play for every position..."):
        strategy_solution = solve_turn(strategy_values)
    mo.md(f"""
    Solved. With these settings, a turn played as well as possible is worth
    **{strategy_solution.value:.3f} points** on average.
    """)
    return strategy_solution, strategy_values


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Should you take one last roll?

    Start at the end, where the question is simplest. You have made three rolls and
    could stop now. If you roll a fourth time, three black dice come with it and
    there are no more decisions afterwards: whatever you hold at the end is your
    score.

    That makes the fourth roll a pure gamble with a known list of outcomes, so its
    expected value is just a probability-weighted average. Stopping is worth the
    points in your hand. Rolling is worth the average of everything the roll could
    do. **Take whichever is larger.**

    Set up a position below. "Locked dice" are the dice you would keep; the rest
    would be rolled again along with two new white dice.
    """)
    return


@app.cell(hide_code=True)
def _():
    last_locked_text = mo.ui.text(value="5 6 7 8", label="Dice you lock before the last roll")
    last_rerolled = mo.ui.slider(
        0, 3, value=1, label="Other dice from this roll that you would re-roll", show_value=True
    )
    mo.hstack([last_locked_text, last_rerolled], justify="start")
    return last_locked_text, last_rerolled


@app.cell(hide_code=True)
def _(last_locked_text, last_rerolled, strategy_solution, strategy_values):
    def _last_roll_view():
        try:
            _locked = parse_dice(last_locked_text.value)
        except ValueError as _error:
            return mo.callout(mo.md(str(_error)), kind="warn")
        _to_roll = int(last_rerolled.value) + 2
        if not 1 <= len(_locked) or len(_locked) + _to_roll > 9:
            return mo.callout(
                mo.md(
                    "By the last roll there are at most 9 white dice in play. "
                    "Lock at least one die, and keep locked dice plus rolled dice to 9 or fewer."
                ),
                kind="warn",
            )
        _stop = strategy_solution.stop_worth(_locked)
        _result = last_roll_outcomes(strategy_solution, _locked, _to_roll)
        _points = np.arange(3, 10)
        _labels = ["Bust", "No score"] + [str(_p) for _p in _points]
        _chances = np.concatenate([[_result["bust"], _result["no_score"]], _result["points"][3:10]])
        _colors = ["black", "tab:red"] + [
            "tab:gray" if _stop is not None and _p <= _stop else "tab:green" for _p in _points
        ]
        _fig, _ax = plt.subplots(figsize=(10, 4.2))
        _bars = _ax.bar(np.arange(len(_labels)), _chances, color=_colors)
        _ax.bar_label(_bars, labels=[f"{_c:.1%}" if _c >= 0.0005 else "" for _c in _chances], padding=2)
        _ax.set_xticks(np.arange(len(_labels)))
        _ax.set_xticklabels(_labels)
        _ax.set_xlabel("How the turn ends if you roll (points scored)")
        _ax.set_ylabel("Probability")
        _ax.set_ylim(0, max(0.5, float(_chances.max()) * 1.15))
        _ax.set_title(
            f"Last roll: lock {format_dice(_locked)}, roll {_to_roll} white and 3 black dice "
            "(green = better than stopping)"
        )
        _fig.tight_layout()
        _stop_text = (
            f"Stopping with **{format_dice(_locked)}** is worth **{_stop:.2f}**."
            if _stop is not None
            else f"**{format_dice(_locked)}** cannot score yet, so stopping is not allowed."
        )
        _verdict = (
            "Rolling is the better choice."
            if _stop is None or _result["worth"] > _stop
            else "Stopping is the better choice."
        )
        return mo.vstack(
            [
                _fig,
                mo.md(
                    f"{_stop_text} Rolling is worth "
                    f"{_result['bust']:.3f} × {strategy_values.bust:.2f} (Bust) + "
                    f"{_result['no_score']:.3f} × {strategy_values.no_score:.2f} (no score) + "
                    f"the points times their chances = **{_result['worth']:.2f}** on average. "
                    f"**{_verdict}**"
                ),
            ]
        )

    _last_roll_view()
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Try locking `5 6 7 8 9 10` with no other dice: a six-point run in the hand is
    usually worth more than the gamble. Then try `5 6 7`. The fewer points you hold,
    the less a Bust costs you and the more the extra dice can add.

    ### How do we handle the earlier rolls?

    The last roll was easy because nothing came after it. The earlier rolls look
    harder: the worth of rolling again on roll 3 depends on what you would then do
    on roll 4.

    The way out is to **work backwards**, a method called **backward induction**.

    1. Work out the worth of every position before the *last* roll, exactly as
       above. Now each of those positions has a number attached.
    2. Go back one roll. For every position there, each choice leads (through the
       dice) to positions whose worth is already known, so each choice's expected
       value is again just a weighted average. Record the best choice and its worth.
    3. Repeat until you reach the first roll.

    Nothing is ever guessed or simulated. The result is exact, because every
    position is treated as its own small "stop or roll" problem with known answers
    downstream. There are 293,930 different groups of up to nine dice, and the
    notebook worked through all of them a moment ago, when it showed "Solved".

    Two simplifications keep this manageable. Only the *count* of each number
    matters, not which physical die shows it. And the black dice matter only
    through which white dice survive them, so their effect can be folded into the
    chances of each surviving group.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### What should you do in this position?

    This is the strategy map in its most direct form. Describe a position and it
    lists every legal choice with its worth, best first.

    Enter the position **after** the Crow dice have been dealt with: locked dice
    are those set aside on earlier rolls, and the dice just rolled are the white
    dice that survived this roll.
    """)
    return


@app.cell(hide_code=True)
def _():
    advisor_roll = mo.ui.dropdown(
        options={"Roll 1": 1, "Roll 2": 2, "Roll 3": 3, "Roll 4 (last)": 4},
        value="Roll 2",
        label="You have just made",
    )
    advisor_locked_text = mo.ui.text(value="6", label="Locked dice")
    advisor_rolled_text = mo.ui.text(value="5 7 7 12", label="Dice just rolled (survivors)")
    mo.hstack([advisor_roll, advisor_locked_text, advisor_rolled_text], justify="start")
    return advisor_locked_text, advisor_roll, advisor_rolled_text


@app.cell(hide_code=True)
def _(advisor_locked_text, advisor_roll, advisor_rolled_text, strategy_solution):
    def _advice():
        try:
            _locked = parse_dice(advisor_locked_text.value)
            _rolled = parse_dice(advisor_rolled_text.value)
        except ValueError as _error:
            return mo.callout(mo.md(str(_error)), kind="warn")
        _roll = int(advisor_roll.value)
        _most = 3 + 2 * (_roll - 1)
        if not _rolled:
            return mo.callout(mo.md("Enter at least one die that was just rolled."), kind="warn")
        if _roll == 1 and (_locked or len(_rolled) != 3):
            return mo.callout(
                mo.md("On roll 1 there are no locked dice and exactly three dice rolled."),
                kind="warn",
            )
        if len(_locked) + len(_rolled) > _most:
            return mo.callout(
                mo.md(f"After roll {_roll} there can be at most {_most} white dice in play."),
                kind="warn",
            )
        _choices = strategy_solution.choices(_roll, _locked, _rolled)
        _best = _choices[0]
        _rows = []
        for _action, _worth in _choices[:12]:
            if _action == "stop":
                _label = "Stop and score"
            else:
                _left = list(_rolled)
                for _die in _action:
                    _left.remove(_die)
                _label = (
                    f"Lock {format_dice(_action)}, roll "
                    f"{len(_left) + 2} white dice"
                )
            _rows.append(
                {
                    "Choice": _label,
                    "Worth (points)": round(_worth, 3),
                    "Behind the best by": round(_best[1] - _worth, 3),
                }
            )
        _headline = (
            "**Best choice: stop and score.**"
            if _best[0] == "stop"
            else f"**Best choice: lock {format_dice(_best[0])} and roll again.**"
        )
        _extra = f" Showing the top 12 of {len(_choices)} choices." if len(_choices) > 12 else ""
        return mo.vstack(
            [
                mo.md(f"{_headline} It is worth {_best[1]:.3f} points on average.{_extra}"),
                mo.ui.table(_rows, selection=None, page_size=12),
            ]
        )

    _advice()
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Look at the "behind the best by" column. Change the position to roll 1 with no
    locked dice and `3 4 6` rolled: the top few choices are within a few hundredths
    of a point of each other. Early in a turn Naasii is forgiving about *which* dice
    you lock. Stopping too early, as in the example above, costs far more.

    ### What does the map say about the first roll?

    After the first roll you must lock at least one of your three dice. A simple way
    to read the map is to ask what one locked die is worth as a starting point: lock
    it, and roll four white dice and one black die.
    """)
    return


@app.cell(hide_code=True)
def _(strategy_solution):
    _faces = np.arange(1, 13)
    seed_worth = np.array(
        [strategy_solution.continue_worth(2, (int(_face),), 4) for _face in _faces]
    )
    _pair = np.full((12, 12), np.nan)
    for _low in range(1, 13):
        for _high in range(_low, 13):
            _pair[_low - 1, _high - 1] = strategy_solution.continue_worth(2, (_low, _high), 3)
            _pair[_high - 1, _low - 1] = _pair[_low - 1, _high - 1]

    seed_fig, (seed_ax, pair_ax) = plt.subplots(1, 2, figsize=(11, 4.6), width_ratios=[1, 1.15])
    seed_ax.bar(
        _faces, seed_worth,
        color=["tab:purple" if _face == 12 else "tab:blue" for _face in _faces],
    )
    seed_ax.set_ylim(float(seed_worth.min()) - 0.3, float(seed_worth.max()) + 0.15)
    seed_ax.set_xticks(_faces)
    seed_ax.set_xlabel("The one die you lock")
    seed_ax.set_ylabel("Worth of the turn from there (points)")
    seed_ax.set_title("Locking one die")
    _image = pair_ax.imshow(_pair, origin="lower", cmap="viridis", extent=(0.5, 12.5, 0.5, 12.5))
    pair_ax.set_xticks(_faces)
    pair_ax.set_yticks(_faces)
    pair_ax.set_xlabel("First locked die")
    pair_ax.set_ylabel("Second locked die")
    pair_ax.set_title("Locking two dice")
    seed_fig.colorbar(_image, ax=pair_ax, label="Worth of the turn (points)")
    seed_fig.tight_layout()
    seed_fig
    return (seed_worth,)


@app.cell(hide_code=True)
def _(seed_worth):
    mo.md(f"""
    A locked **12** is in a class of its own (**{seed_worth[11]:.2f}** points),
    because it is both a wild card and a shield against a black 12. Among ordinary
    numbers the middle of the range is best (a 6 is worth **{seed_worth[5]:.2f}**)
    and the ends are worst (a 1 is worth **{seed_worth[0]:.2f}**), for the reason we
    met in the scorecard chapter: more runs pass through the middle.

    In the right-hand picture, the bright band just off the diagonal is pairs of
    neighbouring numbers, the start of a run. The diagonal itself (a pair of the
    same number, the start of a set) is darker. With up to nine dice in play, runs
    simply have more room to grow than sets.

    The table below summarises best play for all 364 possible opening rolls.
    """)
    return


@app.cell(hide_code=True)
def _(strategy_solution):
    _table = first_roll_table(strategy_solution)
    _shapes: dict[str, dict] = {}
    for _row in _table:
        _entry = _shapes.setdefault(
            _row["shape"], {"chance": 0.0, "worth": 0.0, "locks": [0.0, 0.0, 0.0, 0.0], "example": _row}
        )
        _entry["chance"] += _row["chance"]
        _entry["worth"] += _row["chance"] * _row["worth"]
        _entry["locks"][_row["locks"]] += _row["chance"]
    first_roll_stop_share = sum(_row["chance"] for _row in _table if _row["action"] == "stop")
    first_roll_scoreable_share = sum(
        _row["chance"] for _row in _table if _row["stop_worth"] is not None
    )
    mo.ui.table(
        [
            {
                "Opening roll": _shape,
                "How often": f"{_entry['chance']:.1%}",
                "Stop": f"{_entry['locks'][0] / _entry['chance']:.0%}",
                "Lock 1": f"{_entry['locks'][1] / _entry['chance']:.0%}",
                "Lock 2": f"{_entry['locks'][2] / _entry['chance']:.0%}",
                "Lock 3": f"{_entry['locks'][3] / _entry['chance']:.0%}",
                "Average worth": round(_entry["worth"] / _entry["chance"], 2),
            }
            for _shape, _entry in sorted(_shapes.items(), key=lambda _item: -_item[1]["chance"])
        ],
        selection=None,
        page_size=12,
    )
    return first_roll_scoreable_share, first_roll_stop_share


@app.cell(hide_code=True)
def _(first_roll_scoreable_share, first_roll_stop_share):
    mo.md(f"""
    The opening roll can already score **{first_roll_scoreable_share:.1%}** of the
    time, and best play stops there **{first_roll_stop_share:.1%}** of the time.
    The second roll carries only one black die, so three points in the hand are
    rarely worth protecting that early.

    Notice how often the answer is "lock one die". Locking a die protects it from
    the Crows but also freezes it. Early in the turn it is usually better to keep
    your options open and throw as many dice as you can.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### When does best play stop?

    Here best play is run for a few thousand simulated turns, and every decision is
    recorded. Each cell shows how often best play chose to stop, given the roll just
    made and the points that could be banked at that moment.
    """)
    return


@app.cell(hide_code=True)
def _(strategy_solution):
    _records = decision_log(strategy_solution, 2500, seed=21)
    _rolls, _points, stop_rates, _counts = stop_rate_table(_records)

    stop_fig, stop_ax = plt.subplots(figsize=(10, 3.4))
    _image = stop_ax.imshow(stop_rates, cmap="RdYlGn_r", vmin=0, vmax=1, aspect="auto")
    for _i in range(len(_rolls)):
        for _j in range(len(_points)):
            if _counts[_i, _j] >= 15:
                stop_ax.text(_j, _i, f"{stop_rates[_i, _j]:.0%}", ha="center", va="center")
            else:
                stop_ax.text(_j, _i, "rare", ha="center", va="center", color="gray")
    stop_ax.set_xticks(np.arange(len(_points)))
    stop_ax.set_xticklabels([str(_p) for _p in _points])
    stop_ax.set_yticks(np.arange(len(_rolls)))
    stop_ax.set_yticklabels([f"After roll {_r}" for _r in _rolls])
    stop_ax.set_xlabel("Points you could bank right now")
    stop_ax.set_title("How often best play stops (2,500 simulated turns)")
    stop_fig.colorbar(_image, ax=stop_ax, label="Share of decisions that stop")
    stop_fig.tight_layout()
    stop_fig
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    With a Bust worth +1, best play is bold: it never stops on the first roll, and
    even with six or seven points in hand it usually rolls again. The cells are not
    all 0% or 100% because
    points in hand are not the whole position. Holding a 12 as a shield, or having
    many dice left to throw, both tip the balance toward rolling.

    Move the "what a Bust is worth" slider near the top of the page to a negative
    number and watch this chart turn cautious.

    ### How does best play compare with rules of thumb?

    The chart below is for the default settings (fresh scorecard, Bust worth +1).
    The rules of thumb were each simulated for 40,000 turns; best play is exact.
    """)
    return


@app.cell(hide_code=True)
def _():
    _best = STRATEGY_DATA["sweep"][0]
    _names = list(STRATEGY_DATA["rules_of_thumb"]) + ["Best play (exact)"]
    _points = [_r["mean_points"] for _r in STRATEGY_DATA["rules_of_thumb"].values()] + [
        _best["expected_points"]
    ]
    _busts = [_r["bust_rate"] for _r in STRATEGY_DATA["rules_of_thumb"].values()] + [
        _best["outcomes"]["bust"]
    ]
    _positions = np.arange(len(_names))

    compare_fig, (compare_points_ax, compare_bust_ax) = plt.subplots(1, 2, figsize=(11, 4.2))
    _colors = ["tab:gray"] * (len(_names) - 1) + ["tab:blue"]
    _bars = compare_points_ax.barh(_positions, _points, color=_colors)
    compare_points_ax.bar_label(_bars, labels=[f"{_p:.2f}" for _p in _points], padding=3)
    compare_points_ax.set_yticks(_positions)
    compare_points_ax.set_yticklabels(_names)
    compare_points_ax.invert_yaxis()
    compare_points_ax.set_xlim(0, 4.6)
    compare_points_ax.set_xlabel("Average points per turn")
    compare_points_ax.set_title("Points")
    _bars = compare_bust_ax.barh(_positions, _busts, color=_colors)
    compare_bust_ax.bar_label(_bars, labels=[f"{_b:.1%}" for _b in _busts], padding=3)
    compare_bust_ax.set_yticks(_positions)
    compare_bust_ax.set_yticklabels([])
    compare_bust_ax.invert_yaxis()
    compare_bust_ax.set_xlim(0, 0.27)
    compare_bust_ax.set_xlabel("Chance of a Bust")
    compare_bust_ax.set_title("Bust rate")
    compare_fig.tight_layout()
    compare_fig
    return


@app.cell(hide_code=True)
def _():
    _best = STRATEGY_DATA["sweep"][0]
    _roller = STRATEGY_DATA["rules_of_thumb"]["Never stop early"]
    _outcomes = _best["outcomes"]
    mo.md(f"""
    Best play averages **{_best['expected_points']:.2f} points** a turn, about
    **{_best['expected_points'] - _roller['mean_points']:.2f}** more than the best
    rule of thumb, and it Busts *less* often
    (**{_outcomes['bust']:.1%}** against **{_roller['bust_rate']:.1%}**). It is not
    bolder than "never stop early". It is better at choosing which dice to lock, and
    it knows the few moments when stopping is right.

    Under best play a turn ends in a run **{_outcomes['run']:.1%}** of the time and
    in a set only **{_outcomes['set']:.1%}** of the time. It takes all four rolls
    **{_outcomes['ends_roll_4']:.1%}** of the time, Busts **{_outcomes['bust']:.1%}**
    of the time, and finishes four rolls with nothing to score
    **{_outcomes['no_score']:.1%}** of the time.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### How much does the worth of a Bust matter?

    Everything above depends on one judgement: what a Bust is worth. The chart
    shows how best play changes as that number falls from +1 (the Nizi are all that
    matters) to −3 (a Bust is a small disaster).
    """)
    return


@app.cell(hide_code=True)
def _():
    _sweep = sorted(STRATEGY_DATA["sweep"], key=lambda _row: _row["bust_worth"])
    _worths = np.array([_row["bust_worth"] for _row in _sweep])

    sweep_fig, (sweep_points_ax, sweep_end_ax) = plt.subplots(1, 2, figsize=(11, 4.2))
    sweep_points_ax.plot(
        _worths, [_row["expected_points"] for _row in _sweep], marker="o", color="tab:blue",
        label="Average points scored",
    )
    sweep_points_ax.set_ylim(3.5, 4.2)
    sweep_points_ax.set_xlabel("What a Bust is worth (points)")
    sweep_points_ax.set_ylabel("Average points per turn", color="tab:blue")
    _risk_ax = sweep_points_ax.twinx()
    _risk_ax.plot(
        _worths, [_row["outcomes"]["bust"] for _row in _sweep], marker="s", color="black",
        label="Chance of a Bust",
    )
    _risk_ax.set_ylim(0, 0.25)
    _risk_ax.set_ylabel("Chance of a Bust")
    sweep_points_ax.set_title("Points and risk")
    _bottom = np.zeros(len(_sweep))
    for _roll, _color in zip((1, 2, 3, 4), ("#c6dbef", "#6baed6", "#2171b5", "#08306b")):
        _share = np.array([_row["outcomes"][f"ends_roll_{_roll}"] for _row in _sweep])
        sweep_end_ax.bar(_worths, _share, 0.35, bottom=_bottom, color=_color, label=f"Roll {_roll}")
        _bottom += _share
    sweep_end_ax.set_xlabel("What a Bust is worth (points)")
    sweep_end_ax.set_ylabel("Share of turns ending on each roll")
    sweep_end_ax.set_title("When the turn ends")
    sweep_end_ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=4, frameon=False)
    sweep_fig.tight_layout()
    sweep_fig
    return


@app.cell(hide_code=True)
def _():
    _sweep = {_row["bust_worth"]: _row for _row in STRATEGY_DATA["sweep"]}
    mo.md(f"""
    The points scored barely move: about **{_sweep[1.0]['expected_points']:.2f}**
    when a Bust is worth +1 and **{_sweep[-3.0]['expected_points']:.2f}** when it is
    worth −3. What changes is the risk taken to get them. Fearing the Bust, best
    play stops earlier and Busts
    **{_sweep[-3.0]['outcomes']['bust']:.1%}** of the time instead of
    **{_sweep[1.0]['outcomes']['bust']:.1%}**.

    The highest average *points* come from treating a Bust as worth exactly zero
    (**{_sweep[0.0]['expected_points']:.3f}** points a turn), which makes sense:
    that setting is the one that cares about points and nothing else.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Naasii bridge

    We have an exact answer for a single turn, and it rests on one number we chose
    by judgement: what a Bust, and the box it costs, is really worth. That cannot be
    settled inside one turn. It depends on how many rounds are left and which boxes
    you still have. The last chapter takes the same backward reasoning and applies
    it to the whole game.
    """)
    return


@app.cell(hide_code=True)
def _():
    nav("strategy-map")
    return


if __name__ == "__main__":
    app.run()
