# Naasii-modeling
Modeling the probabilities of the dice game Naasii by Coyote & Crow games

## Naasii
**Naasii** is a push-your-luck dice game for 2-5 players that takes about an hour to play.  Like the Coyote & Crow TTRPG, Naasii is based on 12-sided dice divided into two groups.  Naasii uses 9 white Coyote dice and 3 black Crow dice.

Players attempt to form sets of at least three of the same number or runs of at least three sequential numbers across multiple rolls on their turn.  Each roll after the first provides additional white Coyote dice, but also adds a black Crow die that can cancel dice or even cause the player to bust, ending their turn early with no score.  Players may end their turn after any roll where they can score.

### Resources
- The game's official website: https://coyoteandcrow.net/board-game-resources/#Naasii
- The rules: https://coyoteandcrow.net/wp-content/uploads/2025/12/Naasii-Rules-3.0.pdf
- The scoring sheet: https://coyoteandcrow.net/wp-content/uploads/2023/10/Naasii-Scorecard.pdf

## Marimo notebook
Set up the project environment (Python 3.14+, managed by [uv](https://docs.astral.sh/uv/)):
```bash
uv sync --frozen
```

Edit the notebook:
```bash
.venv/bin/marimo edit naasii-modeling.py
```

Run it in app mode:
```bash
.venv/bin/marimo run naasii-modeling.py
```

Run the notebook-local pytest tests and Marimo's lint check:
```bash
.venv/bin/pytest naasii-modeling.py
.venv/bin/marimo check naasii-modeling.py
```

The notebook also carries its own dependency list, so it can run without the project environment in Marimo's isolated sandbox:
```bash
uv run --with marimo[recommended] marimo edit --sandbox naasii-modeling.py
```
