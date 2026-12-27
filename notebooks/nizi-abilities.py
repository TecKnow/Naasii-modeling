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
app = marimo.App(width="medium", app_title="Are the optional Nizi abilities worth buying?")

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

    from naasii.abilities import (
        ABILITY_COSTS,
        ability_options,
        position_worth,
    )
    from naasii.ability_data import (
        ABILITY_DATA,
    )
    from naasii.analysis import (
        parse_dice,
    )
    from naasii.game import (
        Scorecard,
        TurnValues,
    )
    from naasii.site import (
        nav,
    )
    from naasii.solver import (
        solve_turn,
    )


@app.cell(hide_code=True)
def _():
    nav("nizi-abilities")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Are the optional Nizi abilities worth buying?

    So far Nizi have only been worth points: one point for every three at the end
    of the game. The rulebook's optional rules let you **spend** Nizi instead, on
    nine abilities, after any roll that did not Bust.

    | Cost | Ability | What it does |
    |---|---|---|
    | 1 Nizi | **Adjust** | Change one die up or down by 1 |
    | 1 Nizi | **Re-Roll** | Re-roll 1 or 2 unlocked white dice |
    | 1 Nizi | **Flip** | Flip 1 or 2 unlocked white dice to their opposite sides |
    | 2 Nizi | **Pair** | Give up a matching pair of white dice and receive 4 Nizi |
    | 2 Nizi | **Small** | Score a set or run with just 2 dice |
    | 2 Nizi | **Score** | Give up a white 12 and receive 3 Nizi |
    | 3 Nizi | **Repeat** | Score a box that is already crossed off |
    | 3 Nizi | **Evade** | Re-roll all the dice the Crow dice just eliminated |
    | 3 Nizi | **Wild** | Turn any unlocked white die into a 12 |

    The rulebook describes each ability in a line, so this chapter has to settle
    some details. These are **interpretations**, and the results depend on them:

    - "Unlocked" dice are the white dice from the roll you just made that survived
      the Crow dice.
    - Opposite faces of a twelve-sided die add up to 13, so Flip turns a 1 into a
      12, a 2 into an 11, and so on.
    - Adjust works on any one white die, locked or not. It may turn an 11 into a 12
      but does not wrap around from 12 to 1.
    - Dice thrown again by Re-Roll or Evade do not face the Crow dice a second
      time.
    - Pair and Score cost 2 Nizi and pay back 4 and 3, so they leave you 2 and 1
      Nizi ahead, at the price of the dice.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### How can we put a value on an ability?

    The strategy map already knows the worth of every position when no abilities
    exist. That gives a simple test for any one purchase:

    > Buy the ability, see what position it leaves you in, and look up what that
    > position is worth. If the improvement is bigger than what the Nizi were
    > worth, buy.

    For abilities that involve a re-roll, "the position it leaves you in" is
    uncertain, so we average over every way the dice can land. This is an
    **expected value** again.

    This test looks **one step ahead**: it assumes that after the purchase you
    play on as if abilities did not exist. A player who plans several purchases
    together can do better. So everything on this page is a **lower bound**: the
    abilities are worth at least this much.

    The test needs one more number, the worth of a Nizi. Kept to the end of the
    game, a Nizi is worth ⅓ of a point. We start there and then ask whether that
    is the right number.

    ### Ability advisor

    Enter a position after the Crow dice have been dealt with. The table shows the
    best use of each ability and whether it beats buying nothing.
    """)
    return


@app.cell(hide_code=True)
def _():
    nizi_roll = mo.ui.dropdown(
        options={"Roll 1": 1, "Roll 2": 2, "Roll 3": 3, "Roll 4 (last)": 4},
        value="Roll 2",
        label="You have just made",
    )
    nizi_locked_text = mo.ui.text(value="5", label="Locked dice")
    nizi_rolled_text = mo.ui.text(value="1 9 9", label="Dice just rolled (survivors)")
    nizi_eliminated = mo.ui.number(start=0, stop=7, step=1, value=1, label="Dice eliminated this roll")
    nizi_worth_choice = mo.ui.dropdown(
        options={
            "⅓ point (kept to the end of the game)": 1 / 3,
            "½ point": 0.5,
            "¾ point": 0.75,
            "⅔ point": 2 / 3,
            "1 point": 1.0,
        },
        value="⅓ point (kept to the end of the game)",
        label="A Nizi is worth",
    )
    mo.vstack(
        [
            mo.hstack([nizi_roll, nizi_locked_text, nizi_rolled_text], justify="start"),
            mo.hstack([nizi_eliminated, nizi_worth_choice], justify="start"),
        ]
    )
    return (
        nizi_eliminated,
        nizi_locked_text,
        nizi_roll,
        nizi_rolled_text,
        nizi_worth_choice,
    )


@app.cell(hide_code=True)
def _(nizi_worth_choice):
    # A Bust pays 3 Nizi and a no-score turn 4, at whatever a Nizi is worth.
    nizi_solution = solve_turn(
        TurnValues(
            Scorecard.fresh(),
            bust=3 * nizi_worth_choice.value,
            no_score=4 * nizi_worth_choice.value,
        )
    )
    return (nizi_solution,)


@app.cell(hide_code=True)
def _(
    nizi_eliminated,
    nizi_locked_text,
    nizi_roll,
    nizi_rolled_text,
    nizi_solution,
    nizi_worth_choice,
):
    def _advice():
        try:
            _locked = parse_dice(nizi_locked_text.value)
            _rolled = parse_dice(nizi_rolled_text.value)
        except ValueError as _error:
            return mo.callout(mo.md(str(_error)), kind="warn")
        _roll = int(nizi_roll.value)
        _gone = int(nizi_eliminated.value)
        _most = 3 + 2 * (_roll - 1)
        if not _rolled:
            return mo.callout(mo.md("Enter at least one die that was just rolled."), kind="warn")
        if _roll == 1 and _locked:
            return mo.callout(mo.md("On roll 1 there are no locked dice yet."), kind="warn")
        if len(_locked) + len(_rolled) + _gone > _most:
            return mo.callout(
                mo.md(
                    f"After roll {_roll} there can be at most {_most} white dice, "
                    "counting the ones eliminated this roll."
                ),
                kind="warn",
            )
        _base = position_worth(nizi_solution, _roll, _locked, _rolled)
        _options = ability_options(
            nizi_solution, _roll, _locked, _rolled, _gone, nizi_worth_choice.value
        )
        _rows = [
            {
                "Ability": _option.ability,
                "Best use": _option.detail,
                "Nizi": (
                    f"-{_option.nizi_cost}"
                    if not _option.nizi_payback
                    else f"-{_option.nizi_cost} +{_option.nizi_payback}"
                ),
                "Worth afterwards": round(_option.worth, 3),
                "Gain over buying nothing": round(_option.gain, 3),
            }
            for _option in _options
        ]
        _best = _options[0] if _options else None
        if _best is not None and _best.gain > 1e-9:
            _headline = (
                f"**Buy {_best.ability}: {_best.detail}.** Buying nothing is worth "
                f"{_base:.3f} points; this is worth {_best.worth:.3f} after paying for it."
            )
        else:
            _headline = (
                f"**Buy nothing.** The position is worth {_base:.3f} points and no "
                "ability improves on that after its cost."
            )
        return mo.vstack([mo.md(_headline), mo.ui.table(_rows, selection=None, page_size=10)])

    _advice()
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    "Worth afterwards" already has the Nizi taken off (or added back, for Pair and
    Score). Try the default position, then change the worth of a Nizi and watch
    purchases drop out one by one.

    Two things stand out when you try positions. **A 12 is worth a great deal**,
    and several abilities are cheap ways of making one: Flip turns a 1 into a 12,
    and Adjust turns an 11 into a 12, each for a single Nizi, where the Wild
    ability charges 3. And **Pair** often pays for itself at the end of a turn,
    when a spare matching pair is no longer doing anything.
    """)
    return


@app.cell(hide_code=True)
def _():
    ability_sweep = sorted(ABILITY_DATA["sweep"], key=lambda _row: _row["nizi_worth"])
    ability_free = ability_sweep[0]
    ability_plain = ABILITY_DATA["no_abilities"]
    _names = sorted(ABILITY_COSTS, key=lambda _name: -ability_free["turn"]["bought_per_turn"][_name])
    _counts = [ability_free["turn"]["bought_per_turn"][_name] for _name in _names]

    bought_fig, bought_ax = plt.subplots(figsize=(10, 4))
    _bars = bought_ax.barh(_names[::-1], _counts[::-1], color="tab:blue")
    bought_ax.bar_label(_bars, fmt="%.2f", padding=3)
    bought_ax.set_xlabel("Purchases per turn")
    bought_ax.set_title("What gets bought when every Nizi is valued at ⅓ of a point")
    bought_ax.margins(x=0.12)
    bought_fig.tight_layout()
    mo.vstack(
        [
            mo.md(r"""
    ### What happens if you buy everything that passes the test?

    Suppose you always had Nizi to spend and bought every ability that beat
    buying nothing, valuing a Nizi at ⅓ of a point. Over
    """ + f"{ability_free['turn']['turns']:,} simulated turns, this is what was bought."),
            bought_fig,
        ]
    )
    return ability_free, ability_plain, ability_sweep


@app.cell(hide_code=True)
def _(ability_free, ability_plain):
    _turn = ability_free["turn"]
    _plain = ability_plain["turn"]
    nizi_income = 13.2 / 12 + 3 * _turn["bust"] + 4 * _turn["no_score"]
    mo.md(f"""
    The effect on a turn is large. Average points rise from
    **{_plain['mean_points']:.2f}** to **{_turn['mean_points']:.2f}**, and the
    chance of a Bust falls from **{_plain['bust']:.1%}** to **{_turn['bust']:.1%}**,
    mostly because the extra 12s are also shields against a black 12.

    But look at the bill. This way of playing spends about
    **{-_turn['mean_nizi_change']:.1f} Nizi a turn** (after what Pair and Score pay
    back). In a two-player game your Nizi come from your Lucky Number, about 1.1
    per round, and from your own Busts and no-score turns, which have just become
    rarer: about **{nizi_income:.1f} Nizi a round** in all. You cannot spend
    several times your income.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### What is a Nizi really worth?

    Valuing a Nizi at ⅓ of a point assumed its only other use was to sit on the
    scorecard until the end. Once abilities exist that is no longer true. A Nizi
    spent now is a Nizi you cannot spend on a better opportunity later, and most
    turns offer more good purchases than you can afford.

    Economists call the value of the best alternative use the **opportunity
    cost**. When a resource is scarce, its opportunity cost is higher than its
    face value. Here it is the number to put in the "a Nizi is worth" box: raise
    it, and the test only passes the purchases that give the most improvement per
    Nizi.

    Raising it has a second effect. A Bust pays 3 Nizi and Pair pays 4, so a
    player who values Nizi very highly starts to see a Bust as a good result and
    sells dice that should have been scored. The charts show both effects: as the
    worth of a Nizi rises, spending falls and then turns into hoarding, and the
    points scored fall away.
    """)
    return


@app.cell(hide_code=True)
def _(ability_sweep):
    _worths = [_row["nizi_worth"] for _row in ability_sweep]
    _spend = [-_row["turn"]["mean_nizi_change"] for _row in ability_sweep]
    _income = [
        13.2 / 12 + 3 * _row["turn"]["bust"] + 4 * _row["turn"]["no_score"]
        for _row in ability_sweep
    ]
    _points = [_row["turn"]["mean_points"] for _row in ability_sweep]

    price_fig, (spend_ax, turn_points_ax) = plt.subplots(1, 2, figsize=(11, 4.2))
    spend_ax.axhline(0, color="black", linewidth=0.6)
    spend_ax.plot(_worths, _spend, marker="o", color="tab:red", label="Nizi you would like to spend (net)")
    spend_ax.plot(_worths, _income, marker="s", color="tab:green", label="Nizi you earn")
    spend_ax.set_xlabel("What a Nizi is worth (points)")
    spend_ax.set_ylabel("Nizi per turn")
    spend_ax.set_title("Spending against income")
    spend_ax.legend()
    turn_points_ax.plot(_worths, _points, marker="o", color="tab:blue")
    turn_points_ax.set_xlabel("What a Nizi is worth (points)")
    turn_points_ax.set_ylabel("Average points per turn")
    turn_points_ax.set_title("Points scored with an unlimited purse")
    price_fig.tight_layout()
    price_fig
    return


@app.cell(hide_code=True)
def _(ability_sweep):
    _crossing = next(
        (
            _row["nizi_worth"]
            for _row in ability_sweep
            if -_row["turn"]["mean_nizi_change"]
            <= 13.2 / 12 + 3 * _row["turn"]["bust"] + 4 * _row["turn"]["no_score"]
        ),
        None,
    )
    _where = (
        f"The lines cross at about **{_crossing:g} points per Nizi**"
        if _crossing is not None
        else "The lines do not cross in the range tried"
    )
    mo.md(f"""
    {_where}. Below that you would want to spend more than you have. Above it you
    would leave Nizi unspent, and where the red line goes below zero you are
    collecting Nizi faster than you spend them, at the expense of points.

    So the test for a purchase stays the same, with a stricter exchange rate: an
    ability is worth buying when it improves your position by more than the
    opportunity cost of its Nizi. That is more than ⅓ of a point, but not much
    more, because a Nizi you never get round to spending is only ever worth ⅓.
    """)
    return


@app.cell(hide_code=True)
def _(ability_plain, ability_sweep):
    _worths = [_row["nizi_worth"] for _row in ability_sweep]
    _totals = [_row["game"]["mean_total"] for _row in ability_sweep]
    _errors = [2 * _row["game"]["total_se"] for _row in ability_sweep]
    _plain_total = ability_plain["game"]["mean_total"]

    game_fig, game_ax = plt.subplots(figsize=(10, 4.2))
    game_ax.errorbar(
        _worths, _totals, yerr=_errors, marker="o", color="tab:blue", capsize=3,
        label="Buying abilities",
    )
    game_ax.axhline(_plain_total, color="tab:gray", linestyle="--", label="No abilities")
    game_ax.set_xlabel("What a Nizi is treated as worth when deciding (points)")
    game_ax.set_ylabel("Average final score")
    game_ax.set_title("Two-player games with a real Nizi purse")
    game_ax.legend()
    game_fig.tight_layout()
    ability_best = max(ability_sweep, key=lambda _row: _row["game"]["mean_total"])
    ability_worst = min(ability_sweep, key=lambda _row: _row["game"]["mean_total"])
    mo.vstack(
        [
            mo.md(r"""
    ### Does it work with a real purse?

    The chart above let the purse go negative. To check the idea properly, whole
    two-player games were simulated with a real purse: you start with nothing,
    earn Nizi from your Lucky Number and your Busts, and can only buy what you can
    pay for. Each game used one fixed worth for a Nizi when deciding. At the end,
    leftover Nizi count ⅓ of a point each, as the rules say.
    """),
            game_fig,
        ]
    )
    return ability_best, ability_worst


@app.cell(hide_code=True)
def _(ability_best, ability_free, ability_plain, ability_worst):
    _plain = ability_plain["game"]
    _best = ability_best["game"]
    _free = ability_free["game"]
    mo.md(f"""
    Without abilities the average final score is **{_plain['mean_total']:.1f}**.
    With abilities, deciding as if a Nizi were worth
    **{ability_best['nizi_worth']:g}** points gave the best result:
    **{_best['mean_total']:.1f}**, a gain of
    **{_best['mean_total'] - _plain['mean_total']:.1f} points** over the game. That
    player spent about {_best['mean_nizi_spent']:.0f} Nizi and finished with
    {_best['mean_nizi_left']:.1f}.

    Deciding at the face value of ⅓ still helps
    ({_free['mean_total']:.1f}), but less: that player spends every Nizi the
    moment it arrives, on whatever passes the test, and is often broke when a
    really good purchase comes along. At the other end, a player who treats a
    Nizi as worth {ability_worst['nizi_worth']:g} finishes on
    {ability_worst['game']['mean_total']:.1f}, worse than using no abilities at
    all: that player gives up points for Nizi that end the game worth ⅓ each. The
    error bars are two standard errors either side, from {_plain['games']:,} games
    at each point.

    Both players have the same abilities, so this is not an edge over an opponent
    who also uses them well. It is a measure of how much is lost by ignoring them.
    """)
    return


@app.cell(hide_code=True)
def _(ability_plain):
    _plain_total = ability_plain["game"]["mean_total"]
    _rows = sorted(
        (
            {
                "Only this ability allowed": _name,
                "Cost (Nizi)": ABILITY_COSTS[_name],
                "Bought per turn": round(_row["turn"]["bought_per_turn"][_name], 2),
                "Average final score": round(_row["game"]["mean_total"], 1),
                "Gain over no abilities": round(_row["game"]["mean_total"] - _plain_total, 1),
            }
            for _name, _row in ABILITY_DATA["one_ability"].items()
        ),
        key=lambda _entry: -_entry["Gain over no abilities"],
    )
    ability_single_se = max(_row["game"]["total_se"] for _row in ABILITY_DATA["one_ability"].values())
    mo.vstack(
        [
            mo.md(r"""
    ### Which abilities matter most?

    To separate them, the same games were played with only one ability allowed at
    a time, valuing a Nizi at ⅓ of a point. "Bought per turn" is with an unlimited
    purse; the scores are from games with a real one.
    """),
            mo.ui.table(_rows, selection=None, page_size=10),
        ]
    )
    return (ability_single_se,)


@app.cell(hide_code=True)
def _(ability_single_se):
    mo.md(f"""
    Each score has a standard error of about {ability_single_se:.2f}, so gains
    smaller than about {2.8 * ability_single_se:.1f} points are not clearly
    different from zero.

    **Repeat** shows no gain here because these games were played on a scorecard
    with every box open, where there is nothing to repeat. The advisor above does
    not handle a part-filled scorecard either. Repeat is the one ability this
    chapter has not really tested.

    ### What is still left out?

    - **Planning ahead.** Every purchase was judged one step at a time, and the
      dice were otherwise played as if abilities did not exist. A player who locks
      dice with a later Flip or Adjust in mind would do better.
    - **A changing worth for a Nizi.** One worth was used for the whole game. Near
      the end there are fewer chances left to spend, so the right worth falls back
      toward ⅓.
    - **The scorecard.** Boxes were treated as always open, which the whole-game
      chapter showed costs little in a two-player game.
    - **The interpretations** listed at the top. If your table reads an ability
      differently, the numbers for it change.

    ### Naasii bridge

    The abilities turn Nizi from a consolation prize into a second resource to
    manage. The short version: 12s are worth paying for, the cheap ways of making
    one (Flip a 1, Adjust an 11) are the best purchases in the game, a spare pair
    is worth cashing in, and a Nizi is worth more than the ⅓ of a point printed on
    the scorecard as long as there are turns left to spend it on.
    """)
    return


@app.cell(hide_code=True)
def _():
    nav("nizi-abilities")
    return


if __name__ == "__main__":
    app.run()
