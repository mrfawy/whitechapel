"""Commands as the web API names them (web/command_json.py)."""

import json
import random

import pytest

from commands.game_commands import NightSetup
from components.graph.graph_facade import GraphFacade
from play.session import Session
from tests.bounded import steps
from web.command_json import commandAsJson, commandFromJson

gf = GraphFacade()


def test_every_legal_command_of_a_game_reads_back_as_itself():
    random.seed(3)
    session = Session.hotseat()
    rng = random.Random(1)
    kinds = set()
    for _ in steps(5000):
        legal = session.options()
        if not legal:
            break
        for cmd in legal:
            payload = json.loads(json.dumps(commandAsJson(cmd)))
            assert commandFromJson(payload, gf) == cmd
            kinds.add(payload["command"])
        assert session.play(rng.choice(legal)) == []
    assert kinds >= {"MoveJackNormal", "MovePolice", "PoliceSearch", "PoliceArrest"}


def test_the_hideout_choices_and_special_moves_are_named():
    spot = gf.getAllSpots()[0]
    for name in ("DeclareEscape", "SkipDeclare"):
        assert commandAsJson(commandFromJson({"command": name}, gf)) == {"command": name}
    for name in ("MoveJackAlley", "MoveJackCoach"):
        assert commandAsJson(commandFromJson({"command": name, "to": spot.id}, gf)) == {"command": name, "to": spot.id}


@pytest.mark.parametrize(
    "payload",
    [
        "MoveJackNormal",
        {"to": "x"},
        {"command": "Fly"},
        {"command": "MoveJackNormal"},
        {"command": "MoveJackNormal", "to": "nowhere"},
        {"command": "MoveJackNormal", "to": ["a"]},
        {"command": "MovePolice", "officer": "Police-1", "to": "nowhere"},
        {"command": "MovePolice", "officer": "jack", "to": "nowhere"},
        {"command": "PoliceSearch", "officer": "Police-6"},
    ],
)
def test_a_payload_naming_no_command_raises(payload):
    with pytest.raises(ValueError):
        commandFromJson(payload, gf)


def test_only_a_web_games_commands_are_named():
    with pytest.raises(ValueError):
        commandAsJson(NightSetup(police=(), murders=(), timeOfCrime=1))
