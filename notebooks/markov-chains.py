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
app = marimo.App(width="medium", app_title="How does a strategy become a Markov chain?")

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
        format_dice,
        policy_chain,
    )
    from naasii.game import (
        Scorecard,
        TurnRules,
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
    nav("markov-chains")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## How does a strategy become a Markov chain?

    The strategy map chapter says that a turn played with a fixed strategy is a
    Markov chain, and that choosing the strategy makes it a Markov decision
    process. This page slows down and shows both, on a version of Naasii small
    enough to see all of at once.

    ### Pocket Naasii

    Everything works as in the real game, with smaller numbers.

    | | Real Naasii | Pocket Naasii |
    |---|---|---|
    | Faces on each die | 1 to 12, 12 is wild | 1 to 4, 4 is wild |
    | White dice on the first roll | 3 | 2 |
    | White dice added per later roll | 2 | 1 |
    | Rolls in a turn | up to 4 | up to 3 |
    | Dice needed for a set or run | 3 | 2 |
    | Black dice | one more each roll after the first | the same |

    A black die showing a plain number eliminates matching white dice just rolled,
    and a black 4 is a Bust unless you give up a white 4. A Bust is worth 1 point
    (its Nizi) and a no-score turn 1⅓, as in the main chapter.
    """)
    return


@app.cell(hide_code=True)
def _():
    pocket_rules = TurnRules(sides=4, initial_dice=2, added_dice=1, max_rolls=3, min_pattern=2)
    pocket_solution = solve_turn(
        TurnValues(Scorecard.fresh(pocket_rules)), pocket_rules, track_outcomes=True
    )
    pocket_chain = policy_chain(pocket_solution)
    return pocket_chain, pocket_rules, pocket_solution


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### What has to be in a "state"?

    A process is a **Markov chain** when the chances of what happens next depend
    only on where you are now, not on how you got there. "Where you are now" is the
    **state**, and the definition is really a demand on the state: it must contain
    everything that matters for the future.

    Is the roll number enough of a state for Naasii? No. Two players who have both
    just made roll 2 face different futures if one holds a locked wild and the other
    does not. The roll number alone forgets something that matters.

    Add the dice, though, and the demand is met. Once you know the roll number, the
    locked dice and the dice just rolled, the earlier history adds nothing. That
    triple is the state.

    ### The decision part: best play after the first roll

    In Pocket Naasii the first roll has only ten different results, so the whole
    first decision fits in a table. The worth of each choice was found by working
    backwards from the last roll, exactly as in the main chapter.
    """)
    return


@app.cell(hide_code=True)
def _(pocket_rules, pocket_solution):
    def _describe(_action):
        return "Stop and score" if _action == "stop" else f"Lock {format_dice(_action)}"

    _space = pocket_solution.space
    _rows = []
    for _index in range(_space.offset[2], _space.offset[3]):
        _dice = _space.dice(int(_index))
        _choices = pocket_solution.choices(1, (), _dice)
        _rows.append(
            {
                "First roll": format_dice(_dice),
                "Chance": f"{_space.arrangements[_index] / pocket_rules.sides**2:.1%}",
                "Best choice": _describe(_choices[0][0]),
                "Worth": round(_choices[0][1], 3),
                "Second best": _describe(_choices[1][0]),
                "Its worth": round(_choices[1][1], 3),
            }
        )
    mo.ui.table(_rows, selection=None, page_size=10)
    return


@app.cell(hide_code=True)
def _(pocket_solution):
    mo.md(f"""
    Averaging the "Worth" column, weighted by the chances, gives the worth of the
    whole turn under best play: **{pocket_solution.value:.3f} points**.

    A table like this for *every* state is a complete strategy. Before the table is
    filled in, the turn is a **Markov decision process**: at each state you still
    have a choice to make. Once it is filled in, no choices are left.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### The chain part: the transition matrix

    With the strategy fixed, the dice alone decide where you go next. We can write
    down, for every pair of states, the chance of moving from the first to the
    second in one step. That grid of numbers is the **transition matrix**.

    - Each **row** is a state you might be in. Each **column** is a state you might
      move to.
    - Every row adds up to 1, because you always go somewhere.
    - The states **Bust**, **No score** and **Score** are **absorbing**: once
      there, you stay there. Their rows have a single 1, on the diagonal.

    Here is the transition matrix of Pocket Naasii under best play. States are
    listed in order of roll number, so every move goes rightwards.
    """)
    return


@app.cell(hide_code=True)
def _(pocket_chain):
    _matrix = pocket_chain["matrix"]
    _endings = ("Bust", "No score", "Score 2", "Score 3", "Score 4")
    _groups = ["The five endings" if _g in _endings else _g for _g in pocket_chain["groups"]]
    _starts = [
        _index for _index in range(len(_groups)) if _index == 0 or _groups[_index] != _groups[_index - 1]
    ]
    _shown = np.where(_matrix > 0, _matrix, np.nan)

    chain_fig, chain_ax = plt.subplots(figsize=(9.5, 8))
    _image = chain_ax.imshow(_shown, cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
    for _edge in _starts[1:]:
        chain_ax.axhline(_edge - 0.5, color="lightgray", linewidth=0.6)
        chain_ax.axvline(_edge - 0.5, color="lightgray", linewidth=0.6)
    _centres = [
        (_start + (_starts[_i + 1] if _i + 1 < len(_starts) else len(_groups)) - 1) / 2
        for _i, _start in enumerate(_starts)
    ]
    chain_ax.set_yticks(_centres)
    chain_ax.set_yticklabels([_groups[_start] for _start in _starts])
    chain_ax.set_xticks(_centres)
    chain_ax.set_xticklabels([_groups[_start] for _start in _starts], rotation=60, ha="right")
    chain_ax.set_xlabel("State you move to")
    chain_ax.set_ylabel("State you are in")
    chain_ax.set_title(f"Transition matrix: {len(_groups)} states, blank = impossible move")
    chain_fig.colorbar(_image, ax=chain_ax, label="Chance of the move", shrink=0.8)
    chain_fig.tight_layout()
    chain_fig
    return


@app.cell(hide_code=True)
def _(pocket_chain):
    _groups = pocket_chain["groups"]
    mo.md(f"""
    The chain has **{len(_groups)} states**: the start,
    {sum(_g == 'Deciding after roll 1' for _g in _groups)} positions after roll 1,
    {sum(_g == 'Deciding after roll 2' for _g in _groups)} after roll 2,
    {sum(_g == 'Deciding after roll 3' for _g in _groups)} after roll 3, and the
    five endings. Only positions that best play can actually reach are included.

    Most of the grid is blank. From any one state only a handful of others are
    reachable, which is typical of Markov chains built from games.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Following the probability forward

    The matrix lets us track not one game but all possible games at once. Start
    with all the probability on the "Start" state. One step later it has spread
    over the ten first-roll positions, in proportion to their chances. Each further
    step moves every bit of probability along its row of the matrix.

    In symbols, if \(v_n\) is the list of probabilities of being in each state after
    \(n\) steps and \(P\) is the transition matrix, then

    \[
    v_{n+1} = v_n P, \qquad \text{so} \qquad v_n = v_0 P^n .
    \]

    Use the slider to step forward and watch the probability drain out of the
    "deciding" states and collect in the endings.
    """)
    return


@app.cell(hide_code=True)
def _():
    chain_steps = mo.ui.slider(0, 6, value=2, label="Steps taken", show_value=True)
    chain_steps
    return (chain_steps,)


@app.cell(hide_code=True)
def _(chain_steps, pocket_chain):
    _matrix = pocket_chain["matrix"]
    _groups = pocket_chain["groups"]
    group_names = list(dict.fromkeys(_groups))
    _membership = np.array([[_g == _name for _g in _groups] for _name in group_names], dtype=float)
    _state = np.zeros(len(_groups))
    _state[pocket_chain["start"]] = 1.0
    _history = [_membership @ _state]
    for _ in range(6):
        _state = _state @ _matrix
        _history.append(_membership @ _state)
    chain_history = np.array(_history)
    chain_final_state = _state
    _step = int(chain_steps.value)

    _palette = {
        "Start": "#bdbdbd",
        "Deciding after roll 1": "#c6dbef",
        "Deciding after roll 2": "#6baed6",
        "Deciding after roll 3": "#2171b5",
        "Bust": "black",
        "No score": "tab:red",
        "Score 2": "#c7e9c0",
        "Score 3": "#74c476",
        "Score 4": "#238b45",
    }
    flow_fig, flow_ax = plt.subplots(figsize=(10, 4.4))
    _bottom = np.zeros(7)
    for _column, _name in enumerate(group_names):
        flow_ax.bar(
            np.arange(7), chain_history[:, _column], bottom=_bottom,
            color=_palette.get(_name, "tab:gray"), label=_name,
            edgecolor="white", linewidth=0.5,
        )
        _bottom += chain_history[:, _column]
    flow_ax.axvspan(_step - 0.45, _step + 0.45, fill=False, edgecolor="tab:orange", linewidth=2.5)
    flow_ax.set_xticks(np.arange(7))
    flow_ax.set_xlabel("Steps taken")
    flow_ax.set_ylabel("Share of all possible turns")
    flow_ax.set_title("Where the probability is after each step")
    flow_ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    flow_fig.tight_layout()
    flow_fig
    return chain_final_state, chain_history, group_names


@app.cell(hide_code=True)
def _(chain_history, chain_steps, group_names):
    _step = int(chain_steps.value)
    _shares = ", ".join(
        f"{_name} {_share:.1%}"
        for _name, _share in zip(group_names, chain_history[_step])
        if _share > 0.0005
    )
    mo.md(f"""
    After **{_step}** step{'s' if _step != 1 else ''}: {_shares}.

    A step is either a roll or the act of stopping, so a turn that stops after its
    second roll takes three steps to reach "Score".
    """)
    return


@app.cell(hide_code=True)
def _(chain_final_state, pocket_chain, pocket_solution):
    _groups = pocket_chain["groups"]
    _outcomes = pocket_solution.outcomes
    _from_chain = {
        _name: float(sum(_p for _p, _g in zip(chain_final_state, _groups) if _g == _name))
        for _name in ("Bust", "No score", "Score 2", "Score 3", "Score 4")
    }
    _from_solver = {
        "Bust": _outcomes["bust"],
        "No score": _outcomes["no_score"],
        "Score 2": _outcomes["points_2"],
        "Score 3": _outcomes["points_3"],
        "Score 4": _outcomes["points_4"],
    }
    chain_worth = float(chain_final_state @ pocket_chain["worth"])
    mo.vstack(
        [
            mo.md(r"""
    ### Does the chain agree with working backwards?

    After six steps every turn has ended. The chain's final probabilities are the
    chances of each ending under best play. The solver in the main chapter gets the
    same chances a different way, by carrying them backwards along with the
    worths. The two should match.
    """),
            mo.ui.table(
                [
                    {
                        "Ending": _name,
                        "Markov chain (forwards)": f"{_from_chain[_name]:.4%}",
                        "Solver (backwards)": f"{_from_solver[_name]:.4%}",
                    }
                    for _name in _from_chain
                ],
                selection=None,
            ),
            mo.md(f"""
    Multiplying each ending by its worth and adding up gives the expected worth of
    the turn: **{chain_worth:.6f}** from the chain, against
    **{pocket_solution.value:.6f}** from working backwards.

    So the two views are the same calculation run in opposite directions.
    **Backwards** from the endings tells you the best choice at each state.
    **Forwards** from the start tells you how often each state and each ending is
    actually reached.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Why the real game needs a computer

    Pocket Naasii has a few hundred states. Real Naasii has the same structure with
    twelve-sided dice and up to nine white dice, which makes 293,930 different
    groups of dice and far more positions built from them. Nothing about the method
    changes. There is just far too much of it to do by hand, which is why the
    strategy map is computed and then explored through an advisor rather than
    printed as a table.
    """)
    return


@app.cell(hide_code=True)
def _():
    nav("markov-chains")
    return


if __name__ == "__main__":
    app.run()
