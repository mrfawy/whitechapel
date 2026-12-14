"""Commands as the web API names them (api/command_json.py)."""

import json
import random

import pytest

from whitechapel.api.command_json import commandAsJson, commandFromJson
from whitechapel.core.testing.bounded import steps
from whitechapel.env.commands.game_commands import NightSetup
from whitechapel.env.components.graph.graph_facade import GraphFacade
from whitechapel.play.seating import Seating
from whitechapel.play.session import Session

graphFacade = GraphFacade()


def test_every_legal_command_of_a_game_reads_back_as_itself():
    random.seed(3)
    session = Session(Seating.hotseat())
    rng = random.Random(1)
    kinds = set()
    for _ in steps(5000):
        legal = session.options()
        if not legal:
            break
        for command in legal:
            payload = json.loads(json.dumps(commandAsJson(command)))
            assert commandFromJson(payload, graphFacade) == command
            kinds.add(payload["command"])
        assert session.play(rng.choice(legal)) == []
    assert kinds >= {"MoveJackNormal", "MovePolice", "PoliceSearch", "PoliceArrest"}


def test_the_hideout_choices_and_special_moves_are_named():
    spot = graphFacade.spots()[0]
    for name in ("DeclareEscape", "SkipDeclare"):
        assert commandAsJson(commandFromJson({"command": name}, graphFacade)) == {"command": name}
    for name in ("MoveJackAlley", "MoveJackCoach"):
        assert commandAsJson(commandFromJson({"command": name, "to": spot.id}, graphFacade)) == {
            "command": name,
            "to": spot.id,
        }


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
        commandFromJson(payload, graphFacade)


def test_only_a_web_games_commands_are_named():
    with pytest.raises(ValueError):
        commandAsJson(NightSetup(police=(), murders=(), timeOfCrime=1))
