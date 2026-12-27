# Repository Guidelines

## Project Structure
The project is a small static website of linked Marimo notebooks, published to GitHub Pages.

- [`notebooks/`](notebooks/) holds one Marimo notebook per page; `index.py` is the home page. Pages are either main path (the Naasii story, read in order) or deep dives (optional statistics background linked from a main-path page).
- [`src/naasii/`](src/naasii/) is the shared Python package the notebooks import: `dice.py`, `patterns.py`, `policies.py`, later game modules, and `site.py`, whose `CHAPTERS` list is the single source of truth for page order and navigation.
- [`tests/`](tests/) holds the pytest suite for the package.
- [`scripts/build_site.py`](scripts/build_site.py) exports every notebook to `_site/` so it runs in the reader's browser, and [`.github/workflows/pages.yml`](.github/workflows/pages.yml) tests, builds, and publishes on pushes to `main`.
- [README.md](README.md) documents workflow. Local skills live in `.agents/skills/`, and [`.claude/`](.claude/) mirrors them for Claude.

The official Naasii rules and scorecard PDFs are not ours to redistribute. Link to them; never commit them.

## Build, Test, and Development Commands
Bootstrap a fresh checkout:
```bash
uv sync --frozen
```

Then use the project virtualenv:
```bash
.venv/bin/pytest
.venv/bin/marimo edit notebooks/<slug>.py
.venv/bin/marimo run notebooks/<slug>.py
.venv/bin/marimo check notebooks/*.py
.venv/bin/python scripts/build_site.py
python -m http.server --directory _site
```
`uv sync --frozen` creates and populates `.venv` from `uv.lock` and installs the `naasii` package in editable mode; rerun `uv sync` after dependency changes. After bootstrap, prefer the project `.venv/bin/...` tools for local work and automated tooling to avoid repeated `uv` cache-permission failures in restricted environments. In the Codex sandbox on WSL, `marimo check` has appeared to hang, so use `pytest` for routine validation there and run `marimo check` outside that sandbox when needed. Marimo's `--sandbox` mode no longer applies: a sandboxed notebook cannot import the local `naasii` package.

Links between pages (`sets.html`, `index.html`, and so on) only resolve on the built site, not inside `marimo edit` or `marimo run`. Build the site and serve `_site/` to follow them. The site goes live only from `main`, with Pages set to **Source: GitHub Actions** in the repository settings.

## Notebook Conventions
Target Python 3.14+ with 4-space indentation. Use `snake_case` for functions and locals and `UPPER_CASE` for constants such as `SIDES` and `TRIAL_STEPS`. Keep reusable logic in `src/naasii/` as plain functions, import it by name in the notebook's setup block, and pass notebook values between cells through cell arguments. Avoid duplicate exported names across cells, especially `fig`, `ax`, and `rng`.

Every notebook's `app.setup(hide_code=True)` block holds imports only, starting with the short bootstrap that downloads the shared package when the page runs in the browser (Pyodide). Copy the block from an existing notebook and change only the `from naasii... import` lines. Keep the PEP 723 header listing the third-party packages; Marimo uses it to install them in the browser. Because the browser copy of `naasii` is fetched file by file from a flat manifest, keep the package flat: no subpackages and no data files.

To add a page, add it to `CHAPTERS` in `src/naasii/site.py` in reading order (a deep dive belongs to the nearest main chapter listed before it), create `notebooks/<slug>.py`, and display `nav("<slug>")` in its first and last cells.

Teaching sections should be student-facing: use question-driven headings, introduce formal statistical terms in plain language before going deeper, and end larger units with a brief Naasii bridge to the next question. Narrative and UI-facing cells should usually use `hide_code=True`; show code only when it is part of the lesson.

Prefer built-in Marimo widgets when they fit. Ask before adding a custom widget unless the user explicitly requested one, and suggest a custom widget only when it is clearly better.

## Testing Guidelines
Tests live in `tests/` as ordinary pytest modules, one per package module (`tests/test_patterns.py` covers `src/naasii/patterns.py`). Notebooks hold no tests. Favor deterministic contract tests for helpers, and check exact formulas against brute-force enumeration on small cases. In a fresh checkout, run `uv sync --frozen`, then `.venv/bin/pytest`; when you are not in the Codex sandbox on WSL, also run `.venv/bin/marimo check notebooks/*.py`. After changing a notebook, confirm it still runs top to bottom with `MPLBACKEND=Agg .venv/bin/python notebooks/<slug>.py`, and manually exercise affected sliders and plots.

## Commit and PR Guidelines
Use short imperative sentence-case commit messages. Pull requests should summarize notebook behavior changes, list validation commands, mention Marimo test results when tests changed, and include screenshots for UI or plot changes.

## Skills
Repo-local skills are the source of truth for framework guidance. Use `marimo-notebook` for notebook structure and reactivity questions, `wasm-compatibility` before making WASM or Pyodide claims, and `anywidget-generator` only when a custom widget is warranted.
