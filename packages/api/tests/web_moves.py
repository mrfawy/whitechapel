"""Moves for the web tests, chosen from the `commands` list as a client would:
Jack heads home, the officers stay put and search."""

from collections.abc import Callable

from packages.api.tests.socket_player import SocketPlayer
from thoth.core.testing.bounded import steps
from whitechapel.env.components.graph.graph_facade import GraphFacade
from whitechapel.env.testing.spots import spotDistance

board = GraphFacade()

Commands = list[dict[str, str]]


def named(commands: Commands, name: str) -> Commands:
    return [c for c in commands if c["command"] == name]


def first(commands: Commands, name: str) -> dict[str, str]:
    found = named(commands, name)
    assert found, f"no {name} among {commands}"
    return found[0]


def jackLoc(state: dict) -> str:
    return state["night"]["current"]["jackLoc"]


def headHome(state: dict, commands: Commands) -> dict[str, str]:
    """Jack declares when he can; otherwise the move closest to his hideout
    (as packages/env/tests/test_engine.py's headHome)."""
    if named(commands, "DeclareEscape"):
        return first(commands, "DeclareEscape")
    hideout = board.spot(state["hideouts"][0])
    return min(commands, key=lambda c: spotDistance(board.spot(c["to"]), hideout))


def stayAndSearch(state: dict, commands: Commands) -> dict[str, str]:
    """An officer stays where he is (always legal), then searches (never arrests)."""
    if state["state"] == "HuntingTheMonster":
        here = next(p["node"] for p in state["night"]["current"]["police"] if p["id"] == state["turn"])
        return next(c for c in named(commands, "MovePolice") if c["to"] == here)
    return first(commands, "PoliceSearch")


def nextCommand(state: dict, commands: Commands) -> dict[str, str]:
    return (headHome if state["turn"] == "jack" else stayAndSearch)(state, commands)


def playUntil(player: SocketPlayer, done: Callable[[dict, Commands], bool]) -> tuple[dict, Commands]:
    """Play `nextCommand` until `done(state, commands)`; returns that state and its commands."""
    state = player.state()
    for _ in steps(1000):
        commands = player.commands()
        if done(state, commands):
            return state, commands
        state = player.play(nextCommand(state, commands))
    raise AssertionError("unreachable")
