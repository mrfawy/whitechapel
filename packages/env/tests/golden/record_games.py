"""Record the golden games (packages/env/tests/golden/games.json) from the current code.

Only re-record when a change is *meant* to change how games play (a rule, the
belief, the encoding), and say so in the commit:

    uv run --all-packages python packages/env/tests/golden/record_games.py
"""

import json
from pathlib import Path

from whitechapel.env.testing.replay import GAMES, replay

if __name__ == "__main__":
    games = [replay(*game) for game in GAMES]
    out = Path(__file__).with_name("games.json")
    out.write_text(json.dumps(games, indent=1) + "\n")
    print(
        f"recorded {len(games)} games to {out}: "
        + ", ".join(f"{g['outcome']} ({len(g['actions'])} actions)" for g in games)
    )
