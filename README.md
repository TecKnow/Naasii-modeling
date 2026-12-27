# Naasii-modeling
Modeling the probabilities of the dice game Naasii by Coyote & Crow games

## Naasii
**Naasii** is a push-your-luck dice game for 2-5 players that takes about an hour to play.  Like the Coyote & Crow TTRPG, Naasii is based on 12-sided dice divided into two groups.  Naasii uses 9 white Coyote dice and 3 black Crow dice.

Players attempt to form sets of at least three of the same number or runs of at least three sequential numbers across multiple rolls on their turn.  Each roll after the first provides additional white Coyote dice, but also adds a black Crow die that can cancel dice or even cause the player to bust, ending their turn early with no score.  Players may end their turn after any roll where they can score.

### Resources
- The game's official website: https://coyoteandcrow.net/board-game-resources/#Naasii
- The rules: https://coyoteandcrow.net/wp-content/uploads/2025/12/Naasii-Rules-3.0.pdf
- The scoring sheet: https://coyoteandcrow.net/wp-content/uploads/2023/10/Naasii-Scorecard.pdf

## The notebooks
The project is a small website of linked [Marimo](https://marimo.io) notebooks. Each page answers one question about Naasii. **Main path** pages tell the story in order; **deep dive** pages fill in the statistics behind a main-path page and are optional.

| Path | What it holds |
| --- | --- |
| `notebooks/` | One notebook per page. `index.py` is the home page. |
| `src/naasii/` | The shared Python package the notebooks import: dice, patterns, policies, the full turn rules with Crow dice (`game.py`), the exact turn solver (`solver.py`), the optional Nizi abilities (`abilities.py`), notebook summaries (`analysis.py`), precomputed results (`strategy_data.py`, `game_values.py`, `ability_data.py`), and the site's chapter list and navigation (`site.py`). |
| `tests/` | The pytest suite for the shared package. |
| `scripts/build_site.py` | Builds the static site into `_site/`. |
| `scripts/compute_strategy_data.py` | Recomputes the slower strategy summaries (about two minutes). |
| `scripts/compute_game_values.py` | Recomputes the whole-game box prices and simulated games (about two hours on four cores for every command). |
| `scripts/compute_ability_data.py` | Recomputes the simulated turns and games with Nizi abilities (about fifteen minutes on four cores). |
| `.github/workflows/pages.yml` | Runs the tests and publishes the site to GitHub Pages. |

### Set up
The project needs Python 3.14+ and [uv](https://docs.astral.sh/uv/):
```bash
uv sync --frozen
```
This creates `.venv` and installs the `naasii` package into it in editable mode, which is how the notebooks find the shared code. Marimo's `--sandbox` mode no longer applies, because a sandboxed notebook cannot see the local package.

### Work on a notebook
Edit one page:
```bash
.venv/bin/marimo edit notebooks/sets.py
```

Run one page in app mode:
```bash
.venv/bin/marimo run notebooks/sets.py
```

Links between pages only resolve on the built site, not inside `marimo edit` or `marimo run`.

### Test
```bash
.venv/bin/pytest
```
```bash
.venv/bin/marimo check notebooks/*.py
```

### Build and preview the site
```bash
.venv/bin/python scripts/build_site.py
```
```bash
python -m http.server --directory _site
```
The build exports every notebook to a page that runs Python in the reader's browser, so the site needs no server. The pages download the Python runtime from the internet the first time they load.

### Recompute the stored results
Three chapters show results that are too slow to compute while a page loads, so they are stored in the package and only need recomputing if the rules engine or solver changes:
```bash
.venv/bin/python scripts/compute_strategy_data.py
```
```bash
.venv/bin/python scripts/compute_ability_data.py
```
```bash
.venv/bin/python scripts/compute_game_values.py prices
```
```bash
.venv/bin/python scripts/compute_game_values.py games
```
```bash
.venv/bin/python scripts/compute_game_values.py cards
```
```bash
.venv/bin/python scripts/compute_game_values.py five
```
```bash
.venv/bin/python scripts/compute_game_values.py shorter
```
```bash
.venv/bin/python scripts/compute_game_values.py sample
```
Each command adds its results to `src/naasii/game_values.py` and leaves the others in place. Run `prices` first, because `games` uses its output.

### Publish
The workflow in `.github/workflows/pages.yml` tests and builds on every pull request, and publishes on every push to `main`. The site goes live only after the work is merged to `main` and Pages is switched on once in the repository: **Settings → Pages → Source: GitHub Actions**.

### Add a page
1. Add the chapter to `CHAPTERS` in `src/naasii/site.py`, in reading order, as `main` or `deep-dive`. A deep dive belongs to the nearest main chapter listed before it.
2. Copy an existing notebook's header and setup block into `notebooks/<slug>.py`, and show `nav("<slug>")` in its first and last cells.

The official rules and scorecard PDFs are not ours to redistribute. Link to them; never commit them.
