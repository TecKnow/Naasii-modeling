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
app = marimo.App(width="medium", app_title="What is a scorecard box worth over a whole game?")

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

    from naasii.game_values import (
        GAME_VALUES,
    )
    from naasii.site import (
        nav,
    )
    from naasii.strategy_data import (
        STRATEGY_DATA,
    )


@app.cell(hide_code=True)
def _():
    nav("whole-game")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## What is a scorecard box worth over a whole game?

    The strategy map needed one number it could not supply itself: what it costs to
    lose a scorecard box. A two-player game lasts 11 rounds, and what a box is worth
    depends on how many rounds remain and which other boxes are still open.

    This chapter works that out for the two-player game, where the whole scorecard
    is in use.

    ### Why only the *difference* between boxes matters

    Look at how a turn can end.

    - You score: you cross off the box you scored in.
    - You Bust: you cross off a box of your choice.
    - You roll four times and cannot score: you cross off a box of your choice.

    **Every turn costs exactly one box, whatever happens.** After 11 rounds, 11 of
    your 22 boxes are crossed off and 11 are still open, however well or badly you
    played. So it makes no sense to ask what "a box" is worth in general. The real
    question is *which* box to give up: how much worse off are you losing this box
    rather than the cheapest one available?

    From here on, the **price** of a box means exactly that: the points you expect
    to lose over the rest of the game by giving up that box instead of your least
    useful one. The least useful box has price zero.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### How much can a scorecard hurt one turn?

    Before pricing individual boxes, it helps to see the size of the effect. Each
    row below is one turn played as well as possible, on a different scorecard,
    counting a Bust as worth +1 point.
    """)
    return


@app.cell(hide_code=True)
def _():
    named_cards = GAME_VALUES["named_cards"]
    mo.ui.table(
        [
            {
                "Scorecard": _row["name"],
                "Worth of the turn": round(_row["value"], 2),
                "Average points": round(_row["expected_points"], 2),
                "Bust": f"{_row['bust']:.1%}",
                "Four rolls, no score": f"{_row['no_score']:.1%}",
            }
            for _row in named_cards
        ],
        selection=None,
    )
    return (named_cards,)


@app.cell(hide_code=True)
def _(named_cards):
    _by_name = {_row["name"]: _row for _row in named_cards}
    _fresh = _by_name["Fresh scorecard"]
    _no_sets = _by_name["No Set boxes left"]
    _no_runs = _by_name["No Run boxes left"]
    _middle = _by_name["Only middle Run boxes left (5, 6, 7)"]
    _ends = _by_name["Only end Run boxes left (1, 2, 10, 11)"]
    mo.md(f"""
    Losing **every Set box** costs a turn only
    **{_fresh['value'] - _no_sets['value']:.2f}** points. Losing **every Run box**
    costs **{_fresh['value'] - _no_runs['value']:.2f}** points. Runs are where the
    points are.

    Run boxes also substitute for each other. With only the three middle Run boxes
    left, a turn is still worth **{_middle['value']:.2f}**, almost as much as on a
    fresh scorecard (**{_fresh['value']:.2f}**). With only the four end boxes left
    it is worth **{_ends['value']:.2f}**. A long run can use any box it touches, so
    you need only one well-placed open box, not all eleven.

    In a two-player game you cross off 11 boxes and have 22. You cannot run out,
    and the table says that a few missing boxes hardly matter. So we should expect
    box prices to be small.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### How do you put a price on each box?

    The exact method from the last chapter does not stretch to a whole game. There
    are \(2^{22}\), more than four million, possible scorecards, and each one needs
    its own solved turn for every round. So we **approximate**, in three steps that
    again run backwards from the end of the game.

    1. **Last round.** Nothing comes after it, so a scorecard is worth exactly the
       value of one well-played turn on it. We solve that turn for a sample of
       realistic scorecards.
    2. **Fit a simple model.** We describe those results with the simplest model
       that could work: a base value plus a fixed amount for each open box.

       \[
       \text{worth of the rest of the game} \approx \text{base} + \sum_{\text{open boxes}} \text{price of that box}
       \]

       Finding the prices that match the sample as closely as possible is a
       **linear regression**. "As closely as possible" means making the squared
       differences between the model and the solved turns as small as they can be,
       which is why it is also called **least squares**. The deep dive
       [How does least squares put a price on a box?](least-squares.html) does one
       of these fits step by step.
    3. **Step back one round.** With two rounds left, a turn is solved with those
       prices built in: scoring in a box now costs that box's price, and a Bust
       costs the cheapest open box. That gives the worth of each sampled scorecard
       with two rounds to go. Fit prices again, and repeat back to the first round.

    Each round used 160 sampled scorecards: 120 to fit the prices and 40 held back
    to check them. A check on scorecards the model has never seen is the honest way
    to measure a model, because any model looks good on the data it was fitted to.
    """)
    return


@app.cell(hide_code=True)
def _():
    game_stages = GAME_VALUES["two_players"]["stages"]
    price_rounds_left = mo.ui.slider(
        1, 10, value=6, label="Rounds still to play after this turn", show_value=True
    )
    price_rounds_left
    return game_stages, price_rounds_left


@app.cell(hide_code=True)
def _(game_stages, price_rounds_left):
    selected_stage = game_stages[str(int(price_rounds_left.value))]
    _faces = np.arange(1, 12)
    set_prices = np.array([selected_stage["prices"][f"set_{_f}"] for _f in _faces])
    run_prices = np.array([selected_stage["prices"][f"run_{_f}"] for _f in _faces])

    price_fig, price_ax = plt.subplots(figsize=(10, 4.2))
    _width = 0.4
    price_ax.bar(_faces - _width / 2, set_prices, _width, color="tab:orange", label="Set box")
    price_ax.bar(_faces + _width / 2, run_prices, _width, color="tab:green", label="Run box")
    price_ax.set_xticks(_faces)
    price_ax.set_ylim(0, 0.35)
    price_ax.set_xlabel("Box number")
    price_ax.set_ylabel("Price (points lost over the rest of the game)")
    price_ax.set_title(
        f"Box prices with {int(price_rounds_left.value)} "
        f"round{'s' if int(price_rounds_left.value) != 1 else ''} still to play"
    )
    price_ax.legend()
    price_fig.tight_layout()
    price_fig
    return run_prices, selected_stage, set_prices


@app.cell(hide_code=True)
def _(price_rounds_left, run_prices, selected_stage, set_prices):
    mo.md(f"""
    With {int(price_rounds_left.value)} round{'s' if int(price_rounds_left.value) != 1 else ''}
    to play, the most valuable box is worth only
    **{max(float(set_prices.max()), float(run_prices.max())):.2f} points** more than
    the cheapest. The Run box for 6 is priced at **{run_prices[5]:.2f}**, the Run
    box for 1 at **{run_prices[0]:.2f}**, and Set boxes average
    **{float(set_prices.mean()):.2f}**.

    How good is the model? Across the sampled scorecards the true worth varied by
    about **{selected_stage['worth_spread']:.3f}** points (one standard deviation).
    On the 40 scorecards held back for checking, the model's typical error was
    **{selected_stage['check_rmse']:.3f}** points. Differences between boxes of a few
    hundredths of a point are therefore within the noise; the overall shape is not.
    """)
    return


@app.cell(hide_code=True)
def _(game_stages):
    _rounds = np.arange(1, 11)
    _run_middle = [
        np.mean([game_stages[str(_t)]["prices"][f"run_{_f}"] for _f in (5, 6, 7)]) for _t in _rounds
    ]
    _run_ends = [
        np.mean([game_stages[str(_t)]["prices"][f"run_{_f}"] for _f in (1, 11)]) for _t in _rounds
    ]
    _sets = [
        np.mean([game_stages[str(_t)]["prices"][f"set_{_f}"] for _f in range(1, 12)])
        for _t in _rounds
    ]

    trend_fig, trend_ax = plt.subplots(figsize=(10, 3.8))
    trend_ax.plot(_rounds, _run_middle, marker="o", color="tab:green", label="Middle Run boxes (5, 6, 7)")
    trend_ax.plot(_rounds, _run_ends, marker="s", color="tab:olive", label="End Run boxes (1, 11)")
    trend_ax.plot(_rounds, _sets, marker="^", color="tab:orange", label="Set boxes (average)")
    trend_ax.set_xticks(_rounds)
    trend_ax.set_ylim(0, 0.35)
    trend_ax.set_xlabel("Rounds still to play after this turn")
    trend_ax.set_ylabel("Average price (points)")
    trend_ax.set_title("Box prices through the game")
    trend_ax.legend()
    trend_fig.tight_layout()
    trend_fig
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The hunch from the scorecard chapter holds. Middle Run boxes are the ones worth
    keeping, end Run boxes and Set boxes are cheap, and nothing is expensive. Prices
    are smallest when only one round is left, because a box you will not have time
    to use is worth nothing.

    That gives three practical rules.

    1. **Never take fewer points to save a box.** The biggest price difference is
       well under one point, so the highest-scoring pattern is always right.
    2. **When a run gives a choice of boxes, cross off the one nearest the end** of
       the scorecard (closest to 1 or 11).
    3. **When you Bust, cross off a Set box or an end Run box.**

    It also settles the question the strategy map left open. A Bust pays 3 Nizi,
    worth 1 point, and costs only the cheapest open box, whose price is zero by
    definition. So **treating a Bust as worth about +1 point was right**, and the
    bold strategy map from the last chapter is the one to use.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Do the prices help in practice?

    A model is only useful if acting on it works. So complete solo games were
    played by computer, every turn played with the exact best strategy for that
    scorecard, in two ways:

    - **Using the prices**: each turn's best play takes the box prices into account,
      and a Bust crosses off the cheapest box.
    - **Ignoring the scorecard's future**: each turn is played for itself, a run
      crosses off its lowest-numbered box, and a Bust crosses off a random box.

    The totals count 1 point for every 3 Nizi earned from Busts and no-score turns.
    """)
    return


@app.cell(hide_code=True)
def _():
    def _totals(_label):
        _games = GAME_VALUES["games"][_label]
        return np.array(_games["points"]) + np.array(_games["nizi"]) / 3

    totals_with = _totals("with_prices")
    totals_without = _totals("without_prices")
    _bins = np.arange(20, 76, 4)

    games_fig, games_ax = plt.subplots(figsize=(10, 4.2))
    games_ax.hist(
        [totals_without, totals_with], bins=_bins, color=["tab:gray", "tab:blue"],
        label=[
            f"Ignoring the future (mean {totals_without.mean():.1f})",
            f"Using the prices (mean {totals_with.mean():.1f})",
        ],
    )
    games_ax.set_xlabel("Total for an 11-round game (points, including Nizi)")
    games_ax.set_ylabel("Number of games")
    games_ax.set_title(f"{len(totals_with)} simulated games each way")
    games_ax.legend()
    games_fig.tight_layout()
    games_fig
    return totals_with, totals_without


@app.cell(hide_code=True)
def _(game_stages, totals_with, totals_without):
    _n = len(totals_with)
    _se_with = totals_with.std(ddof=1) / np.sqrt(_n)
    _se_without = totals_without.std(ddof=1) / np.sqrt(_n)
    _difference = totals_with.mean() - totals_without.mean()
    _se_difference = float(np.sqrt(_se_with**2 + _se_without**2))
    mo.md(f"""
    Using the prices averaged **{totals_with.mean():.1f}** points a game and
    ignoring the future averaged **{totals_without.mean():.1f}**, a difference of
    **{_difference:+.1f}**.

    Is that difference real? A single game total swings a lot (its standard
    deviation here is about {totals_with.std(ddof=1):.0f} points), so an average of
    {_n} games is still uncertain. The **standard error** measures that uncertainty:
    it is the standard deviation divided by the square root of the number of games,
    about {_se_with:.2f} points for each average and {_se_difference:.2f} for the
    difference between them. A difference needs to be around two standard errors or
    more before we should believe it, so here the honest reading is that the prices
    make **{'a small but real difference' if abs(_difference) > 2 * _se_difference else 'no difference we can detect'}**.

    That matches what the prices themselves said: they are small, so using them can
    only gain a little. The model's own prediction for a whole game played from a
    fresh scorecard is **{game_stages['11']['start_worth']:.1f}** points.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### What about your Lucky Number?

    Before the game each player picks a Lucky Number from 1 to 11. Whenever a white
    die rolled by *another* player shows that number, you gain 1 Nizi, even if the
    die is then eliminated.

    Two questions: which number should you pick, and what is it worth?

    Linearity of expectation answers both at once. Every white die an opponent
    throws shows your number with probability \(1/12\), whichever number it is. So
    your expected Nizi are simply the number of white dice your opponent throws,
    divided by 12. **Every Lucky Number is equally good.**
    """)
    return


@app.cell(hide_code=True)
def _():
    _best = STRATEGY_DATA["sweep"][0]
    dice_per_turn = _best["outcomes"]["white_dice_rolled"]
    lucky_nizi_per_turn = dice_per_turn / 12
    own_nizi_per_turn = 3 * _best["outcomes"]["bust"] + 4 * _best["outcomes"]["no_score"]
    mo.md(f"""
    Under best play a turn throws **{dice_per_turn:.1f} white dice** on average,
    counting every re-roll. So each opponent turn is worth
    {dice_per_turn:.1f} ÷ 12 = **{lucky_nizi_per_turn:.2f} Nizi** to you.

    In a two-player game your opponent takes 11 turns, for about
    **{11 * lucky_nizi_per_turn:.1f} Nizi**, or
    **{11 * lucky_nizi_per_turn / 3:.1f} points**. For comparison, your own Busts
    and no-score turns bring in about {own_nizi_per_turn:.2f} Nizi a turn, or
    {11 * own_nizi_per_turn:.1f} Nizi over the game.

    Your Lucky Number income does not depend on anything you do, so it does not
    change the strategy map. It does mean a bold opponent, who throws more dice,
    pays you slightly more than a cautious one.
    """)
    return


@app.cell(hide_code=True)
def _(game_stages):
    _best = STRATEGY_DATA["sweep"][0]
    _lucky_points = 11 * _best["outcomes"]["white_dice_rolled"] / 12 / 3
    _own = game_stages["11"]["start_worth"]
    mo.md(f"""
    ### So what is a good score?

    Putting the pieces together for a two-player game played as well as possible:

    | Source | Points |
    |---|---|
    | Your own 11 turns (points scored, plus Nizi from Busts) | {_own:.1f} |
    | Lucky Number Nizi from your opponent's 11 turns | {_lucky_points:.1f} |
    | **Expected final score** | **{_own + _lucky_points:.1f}** |

    That is about {(_own + _lucky_points) / 11:.1f} points a round.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Which boxes should you give up before a shorter game?

    With more than two players the game is shorter, and before it starts each
    player crosses off the same number of Set boxes and Run boxes as there are
    unused rounds. In a five-player game there are only 5 rounds, so each player
    keeps just 5 Set boxes and 5 Run boxes, and chooses which.

    Here the choice of boxes matters more, because there are only as many of each
    kind as there are turns. The same pricing method was run for a five-round game
    with three different sets of Run boxes kept (the Set boxes kept were the same
    each time, since every Set box is alike).
    """)
    return


@app.cell(hide_code=True)
def _():
    five_player_rows = sorted(GAME_VALUES["five_players"], key=lambda _row: -_row["start_worth"])
    mo.ui.table(
        [
            {
                "Run boxes kept": _row["label"],
                "Expected total for your 5 turns": round(_row["start_worth"], 2),
                "Per turn": round(_row["start_worth"] / 5, 2),
            }
            for _row in five_player_rows
        ],
        selection=None,
    )
    return (five_player_rows,)


@app.cell(hide_code=True)
def _(five_player_rows):
    _best, _worst = five_player_rows[0], five_player_rows[-1]
    mo.md(f"""
    The best of the three is **{_best['label'].lower()}**, worth
    **{_best['start_worth']:.2f}** points over the game, and the worst is
    **{_worst['label'].lower()}** at **{_worst['start_worth']:.2f}**: a gap of
    **{_best['start_worth'] - _worst['start_worth']:.2f}** points from a decision
    made before the first die is thrown. In a game where a good turn is worth
    about four points, that is worth getting right.

    The top two choices are only
    **{five_player_rows[0]['start_worth'] - five_player_rows[1]['start_worth']:.2f}**
    apart, which is within the model's error, so treat them as equally good. What
    matters is not being left with only boxes near the ends.

    These totals count your own turns only (points plus Nizi from Busts), not Lucky
    Number income, and only these three choices were compared.
    """)
    return


@app.cell(hide_code=True)
def _():
    _rows = GAME_VALUES["shorter_games"]
    _gaps = {
        _players: max(_r["start_worth"] for _r in _rows if _r["players"] == _players)
        - min(_r["start_worth"] for _r in _rows if _r["players"] == _players)
        for _players in (3, 4)
    }
    mo.vstack(
        [
            mo.md(r"""
    The same comparison for three and four players, keeping either the middle Run
    boxes or the ones nearest the ends:
    """),
            mo.ui.table(
                [
                    {
                        "Players": _r["players"],
                        "Rounds": _r["rounds"],
                        "Run boxes kept": _r["label"],
                        "Expected total for your turns": round(_r["start_worth"], 2),
                        "Per turn": round(_r["start_worth"] / _r["rounds"], 2),
                    }
                    for _r in _rows
                ],
                selection=None,
            ),
            mo.md(f"""
    Keeping the middle is better each time, by **{_gaps[3]:.2f}** points with three
    players and **{_gaps[4]:.2f}** with four. The shorter the game, the fewer boxes
    you keep and the more the choice matters.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### What is still left out?

    This model answers "how do I score the most points on average?" Several things
    about a real game are not in it yet.

    - **Winning is not the same as scoring.** A player who is behind near the end
      should take more risk than the map says, and a player who is ahead should
      take less. Modelling that means tracking both players' scores.
    - **Whole Nizi.** Nizi convert at 3 for 1 point with the remainder lost, and we
      treated each Nizi as a third of a point.
    - **Every way of choosing boxes.** For three to five players only two or three
      ways of choosing which boxes to keep were compared, not all of them.
    - **The optional Nizi abilities**, which let you spend Nizi to change dice.
      The next chapter takes those on.
    - **The price model is approximate.** It assumes a box is worth the same
      whatever else is open, which the first table shows is not quite true.

    ### Naasii bridge

    We started by asking whether a twelve-sided die is fair and now have an exact
    map of how to play a turn and a price for every box on the scorecard. The
    short version: build runs, treasure your 12s, keep rolling longer than feels
    comfortable, and when you must give up a box, give up one near the edge.

    All of that treats Nizi as points you collect. The optional rules let you
    spend them instead, which is the last question: are the abilities worth
    buying?
    """)
    return


@app.cell(hide_code=True)
def _():
    nav("whole-game")
    return


if __name__ == "__main__":
    app.run()
