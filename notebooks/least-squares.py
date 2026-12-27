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
app = marimo.App(width="medium", app_title="How does least squares put a price on a box?")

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


@app.cell(hide_code=True)
def _():
    nav("least-squares")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## How does least squares put a price on a box?

    The whole-game chapter says box prices were found by **linear regression**,
    also called **least squares**. This page does one of those fits in front of you,
    on the real data, so you can see what the method is doing and where it can go
    wrong.

    ### The data

    Take the last round of a two-player game. Ten boxes have been crossed off and
    twelve are still open. For 160 different realistic scorecards at that point, the
    turn was solved exactly, giving the **worth** of that scorecard: the expected
    value of one well-played turn on it.

    So the data is a table with 160 rows. Each row is a scorecard (which of the 22
    boxes are open) and one number (its worth). The question is how the open boxes
    explain the worth.
    """)
    return


@app.cell(hide_code=True)
def _():
    _sample = GAME_VALUES["last_round_sample"]
    box_names = _sample["boxes"]
    card_table = np.array(_sample["cards"], dtype=float)
    card_worths = np.array(_sample["worths"])
    fit_count = int(_sample["fit_cards"])
    open_runs_count = card_table[:, 11:].sum(axis=1)
    open_middle_runs = card_table[:, 14:19].sum(axis=1)
    mo.md(f"""
    The sample has **{len(card_worths)} scorecards**. Their worth ranges from
    **{card_worths.min():.2f}** to **{card_worths.max():.2f}** points, with a mean
    of **{card_worths.mean():.2f}** and a standard deviation of
    **{card_worths.std():.3f}**. That spread is what the prices have to explain.
    """)
    return (
        box_names,
        card_table,
        card_worths,
        fit_count,
        open_middle_runs,
        open_runs_count,
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Start with one explanation at a time

    Before using all 22 boxes, try to explain the worth with a single number about
    the scorecard. A straight-line model says

    \[
    \text{worth} \approx a + b \times x ,
    \]

    where \(x\) is the number we chose, \(a\) is the **intercept** (the predicted
    worth when \(x\) is zero) and \(b\) is the **slope** (how much the prediction
    rises for each extra unit of \(x\)).

    No line passes through every point. The gap between a point and the line is
    called a **residual**. Least squares picks the line that makes the *sum of the
    squared residuals* as small as possible. Squaring does two jobs: it stops
    positive and negative gaps cancelling out, and it punishes big misses more than
    small ones.
    """)
    return


@app.cell(hide_code=True)
def _():
    single_predictor = mo.ui.dropdown(
        options=["Open Run boxes", "Open middle Run boxes (4 to 8)", "Open Set boxes"],
        value="Open Run boxes",
        label="Explain the worth using",
    )
    single_predictor
    return (single_predictor,)


@app.cell(hide_code=True)
def _(
    card_table,
    card_worths,
    open_middle_runs,
    open_runs_count,
    single_predictor,
):
    _choices = {
        "Open Run boxes": open_runs_count,
        "Open middle Run boxes (4 to 8)": open_middle_runs,
        "Open Set boxes": card_table[:, :11].sum(axis=1),
    }
    _x = _choices[single_predictor.value]
    single_slope, single_intercept = np.polyfit(_x, card_worths, 1)
    _predicted = single_intercept + single_slope * _x
    single_r_squared = 1 - ((card_worths - _predicted) ** 2).sum() / (
        (card_worths - card_worths.mean()) ** 2
    ).sum()
    _rng = np.random.default_rng(0)
    _jitter = _rng.uniform(-0.15, 0.15, size=len(_x))

    single_fig, single_ax = plt.subplots(figsize=(10, 4.2))
    single_ax.scatter(_x + _jitter, card_worths, color="tab:gray", alpha=0.6, s=18, label="One scorecard")
    _line_x = np.array([_x.min() - 0.3, _x.max() + 0.3])
    single_ax.plot(
        _line_x, single_intercept + single_slope * _line_x, color="tab:blue", linewidth=2,
        label="Least-squares line",
    )
    single_ax.set_xlabel(single_predictor.value)
    single_ax.set_ylabel("Worth of the scorecard (points)")
    single_ax.set_title("One explanation at a time")
    single_ax.legend()
    single_fig.tight_layout()
    single_fig
    return single_intercept, single_r_squared, single_slope


@app.cell(hide_code=True)
def _(single_intercept, single_predictor, single_r_squared, single_slope):
    mo.md(f"""
    The fitted line is worth ≈ **{single_intercept:.3f}** +
    **{single_slope:+.4f}** × ({single_predictor.value.lower()}). Each extra one
    changes the predicted worth by {single_slope:+.4f} points.

    A common summary of how well a line fits is **R²**, the share of the spread in
    the data that the line accounts for: 0 means the line is no better than always
    guessing the average, and 1 means it passes through every point. Here
    **R² = {single_r_squared:.2f}**.

    Try the three choices. Counting all open Run boxes explains some of the worth.
    Counting only the middle ones explains more. Counting Set boxes explains almost
    nothing here, and its slope is not really about sets at all: every scorecard in
    the sample has exactly twelve open boxes, so more Set boxes means fewer Run
    boxes. That kind of entanglement is why we need to look at all the boxes at
    once.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Using every box at once

    The full model gives each box its own slope, which is its price:

    \[
    \text{worth} \approx \text{base} + \sum_{\text{boxes}} \text{price}_{\text{box}} \times [\text{box is open}] .
    \]

    The square bracket is 1 if the box is open and 0 if it is crossed off. A
    yes-or-no column like that is called an **indicator variable** (or dummy
    variable). The data becomes a grid with one row per scorecard and one 0/1
    column per box, the **design matrix**, and least squares finds the 22 prices
    and the base together.

    The cell below is the whole fit. The first 120 scorecards are used to find the
    prices and the last 40 are set aside.
    """)
    return


@app.cell
def _(card_table, card_worths, fit_count):
    # One column of ones for the base, then one 0/1 column per box.
    design = np.column_stack([np.ones(len(card_table)), card_table])
    coefficients, *_ = np.linalg.lstsq(design[:fit_count], card_worths[:fit_count], rcond=None)

    # Only differences between boxes mean anything, so call the cheapest box zero.
    fitted_prices = coefficients[1:] - coefficients[1:].min()
    fitted_worths = design @ coefficients
    mo.show_code()
    return design, fitted_prices, fitted_worths


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    There is one wrinkle, hidden in the last line of that cell. Every scorecard in
    the sample has exactly twelve open boxes. So if you added 1 to every price and
    subtracted 12 from the base, every prediction would be unchanged. The data
    cannot tell those two answers apart: the prices are only **identified** up to a
    shared constant. Statisticians call this **collinearity**, meaning one column of
    the design matrix can be built from the others.

    It is the same fact the main chapter stated in words, that every turn costs
    exactly one box so only differences between boxes matter. The fix is to choose a
    convention. Ours is that the cheapest box has price zero.
    """)
    return


@app.cell(hide_code=True)
def _(box_names, card_worths, fit_count, fitted_prices, fitted_worths):
    _faces = np.arange(1, 12)
    _set_prices = fitted_prices[:11]
    _run_prices = fitted_prices[11:]
    fit_rmse = float(np.sqrt(np.mean((fitted_worths[:fit_count] - card_worths[:fit_count]) ** 2)))
    check_rmse = float(np.sqrt(np.mean((fitted_worths[fit_count:] - card_worths[fit_count:]) ** 2)))

    full_fig, (full_price_ax, full_check_ax) = plt.subplots(1, 2, figsize=(11, 4.4))
    _width = 0.4
    full_price_ax.bar(_faces - _width / 2, _set_prices, _width, color="tab:orange", label="Set box")
    full_price_ax.bar(_faces + _width / 2, _run_prices, _width, color="tab:green", label="Run box")
    full_price_ax.set_xticks(_faces)
    full_price_ax.set_xlabel("Box number")
    full_price_ax.set_ylabel("Fitted price (points)")
    full_price_ax.set_title(f"The {len(box_names)} fitted prices")
    full_price_ax.legend()
    full_check_ax.scatter(
        fitted_worths[:fit_count], card_worths[:fit_count], color="tab:gray", s=16, alpha=0.6,
        label="Used for fitting",
    )
    full_check_ax.scatter(
        fitted_worths[fit_count:], card_worths[fit_count:], color="tab:red", s=22,
        label="Set aside",
    )
    _limits = [card_worths.min() - 0.03, card_worths.max() + 0.03]
    full_check_ax.plot(_limits, _limits, color="black", linewidth=1, linestyle="--")
    full_check_ax.set_xlabel("Worth predicted by the prices")
    full_check_ax.set_ylabel("True worth (solved exactly)")
    full_check_ax.set_title("Prediction against truth")
    full_check_ax.legend()
    full_fig.tight_layout()
    full_fig
    return check_rmse, fit_rmse


@app.cell(hide_code=True)
def _(card_worths, check_rmse, fit_rmse):
    mo.md(f"""
    On the left are the prices: a hump across the Run boxes and little for the Set
    boxes, the same shape as in the main chapter. On the right, every point on the
    dashed line would be a perfect prediction.

    The typical miss (the **root mean squared error**, the square root of the
    average squared residual) is **{fit_rmse:.3f}** points on the scorecards used
    for fitting and **{check_rmse:.3f}** on the ones set aside. Compare both with
    the spread of the worths themselves, **{card_worths.std():.3f}**. On the
    scorecards set aside the prices account for about
    **{1 - (check_rmse / card_worths[-40:].std()) ** 2:.0%}** of the variation, so
    in the last round they capture the main pattern but far from everything.

    The misses are not random. The points far below the dashed line are scorecards
    with very few Run boxes left, which are worth much less than adding up prices
    suggests. Boxes interact: a Run box is worth more when few others remain. A
    model that only adds cannot show that. With more rounds to play the
    interactions average out and the same model fits much better, as the error
    figures in the main chapter show.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Why set scorecards aside?

    The error on the fitting data always flatters the model, because the prices
    were chosen to make exactly that error small. With 23 numbers to choose (22
    prices and a base), a fit to only 23 scorecards can pass through every one of
    them and still be useless on the next scorecard. Fitting the noise instead of
    the pattern is called **overfitting**.

    The chart refits the prices using only the first \(n\) scorecards, for every
    \(n\), and measures the error two ways: on those same scorecards, and on the 40
    that were never used.
    """)
    return


@app.cell(hide_code=True)
def _(card_worths, design, fit_count):
    _sizes = np.arange(8, fit_count + 1)
    _inside, _outside = [], []
    for _n in _sizes:
        _solution, *_ = np.linalg.lstsq(design[:_n], card_worths[:_n], rcond=None)
        _guess = design @ _solution
        _inside.append(np.sqrt(np.mean((_guess[:_n] - card_worths[:_n]) ** 2)))
        _outside.append(np.sqrt(np.mean((_guess[fit_count:] - card_worths[fit_count:]) ** 2)))
    overfit_outside = np.array(_outside)

    overfit_fig, overfit_ax = plt.subplots(figsize=(10, 4.2))
    overfit_ax.plot(_sizes, _inside, color="tab:gray", label="Error on the scorecards used for fitting")
    overfit_ax.plot(_sizes, _outside, color="tab:red", label="Error on the 40 scorecards set aside")
    overfit_ax.axvline(23, color="black", linestyle=":", linewidth=1)
    overfit_ax.text(23.5, overfit_ax.get_ylim()[1] * 0.9, "23 numbers to fit", va="top")
    overfit_ax.set_xlabel("Scorecards used for fitting")
    overfit_ax.set_ylabel("Typical error (points)")
    overfit_ax.set_title("More data closes the gap between flattering and honest error")
    overfit_ax.legend(loc="center right")
    overfit_fig.tight_layout()
    overfit_fig
    return (overfit_outside,)


@app.cell(hide_code=True)
def _(overfit_outside):
    mo.md(f"""
    With fewer scorecards than numbers to fit, the grey line sits at zero: the model
    reproduces its own data perfectly. The red line tells the truth. Over that
    stretch the honest error is as high as **{overfit_outside.max():.2f}** points,
    several times the spread of the worths themselves, so those prices are worse
    than guessing the average. Once there are more scorecards than numbers the red
    line drops sharply, the two lines come together, and the honest error settles
    at about **{overfit_outside[-1]:.3f}** points.

    That is why each round in the main chapter used 120 scorecards to fit and
    reported the error on 40 others.

    ### What to take away

    - Least squares finds the straight-line model with the smallest total squared
      miss.
    - Yes-or-no facts become 0/1 columns, and each one gets its own slope.
    - When columns always add up to the same thing, only differences can be
      measured. Choose a convention and say what it is.
    - Judge a model on data it has not seen.
    """)
    return


@app.cell(hide_code=True)
def _():
    nav("least-squares")
    return


if __name__ == "__main__":
    app.run()
