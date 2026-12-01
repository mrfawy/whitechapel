"""Seeded whole games play exactly as recorded (tests/golden/): the same actions,
rewards, observations and outcome. A refactor must not change how the game plays;
a deliberate rule change re-records them (tests/golden/record_games.py)."""

import json
from pathlib import Path

import pytest

pytest.importorskip("torch")  # the env's policies need the train group

from tests.golden.replay import replay  # noqa: E402

GOLDEN = json.loads((Path(__file__).parent / "golden" / "games.json").read_text())


@pytest.mark.parametrize("game", GOLDEN, ids=lambda g: f"seed{g['seed']}-{g['jack']}-vs-{g['police']}")
def test_a_seeded_game_plays_exactly_as_recorded(game):
    now = replay(game["seed"], game["jack"], game["police"])
    assert now["actions"] == game["actions"]
    assert now["outcome"] == game["outcome"]
    assert now["digest"] == game["digest"]  # observations and rewards, step by step
