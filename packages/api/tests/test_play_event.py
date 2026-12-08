"""The generic `play` event and the `commands` list: every legal move of a web
game, whole games included (seeded: packages/api/tests/conftest.py)."""

from packages.api.tests.web_moves import board, first, headHome, jackLoc, named, nextCommand, playUntil
from whitechapel.core.testing.bounded import steps


def onHideout(state, commands) -> bool:
    return bool(named(commands, "DeclareEscape"))


def test_a_whole_game_through_the_play_event(player):
    state = player.state()
    phases, nights, declared = set(), set(), 0
    for _ in steps(3000):
        if state["gameOver"]:
            break
        commands = player.commands()
        command = nextCommand(state, commands)
        assert command in commands
        phases.add(state["state"])
        nights.add(state["night"]["current"]["id"])
        declared += command["command"] == "DeclareEscape"
        state = player.play(command)
    assert phases == {"EscapeTheNight", "HuntingTheMonster", "CluesAndSuspicion"}
    assert nights == {0, 1, 2, 3} and declared == 4  # home every night (as packages/env/tests/test_game.py, same seed)
    assert state["state"] == "GameEndState" and jackLoc(state) == state["hideouts"][0]
    assert player.commands() == []
    assert player.toasts("play", {"command": "DeclareEscape"}) == ["Nobody moves now: the game is over"]


def test_the_commands_are_whoever_acts_now(player):
    state = player.state()
    assert state["turn"] == "jack"
    assert {c["command"] for c in player.commands()} == {"MoveJackNormal", "MoveJackAlley", "MoveJackCoach"}
    state = player.play(headHome(state, player.commands()))
    commands = player.commands()
    assert state["turn"] == "Police-1"
    assert commands and all(c["command"] == "MovePolice" and c["officer"] == "Police-1" for c in commands)
    state, commands = playUntil(player, lambda state, commands: state["state"] == "CluesAndSuspicion")
    assert {c["command"] for c in commands} == {"PoliceSearch", "PoliceArrest"}
    assert {c["officer"] for c in commands} == {state["turn"]}


def test_jack_on_his_hideout_declares_his_escape(player):
    state, commands = playUntil(player, onHideout)
    assert sorted(c["command"] for c in commands) == ["DeclareEscape", "SkipDeclare"]
    assert jackLoc(state) == state["hideouts"][0]
    night = state["night"]["current"]["id"]
    after = player.play({"command": "DeclareEscape"})
    assert after["night"]["current"]["id"] == night + 1  # the next night: Jack starts at its crime scene
    assert after["turn"] == "jack" and jackLoc(after) != state["hideouts"][0]


def test_jack_on_his_hideout_may_stay_silent(player):
    state, _ = playUntil(player, onHideout)
    after = player.play({"command": "SkipDeclare"})
    assert after["night"]["current"]["id"] == state["night"]["current"]["id"]  # the night goes on
    assert after["turn"] == "Police-1" and jackLoc(after) == state["hideouts"][0]


def test_jack_takes_an_alley_and_a_coach(player):
    _, commands = playUntil(player, lambda state, commands: bool(named(commands, "MoveJackAlley")))
    alley = first(commands, "MoveJackAlley")
    state = player.play(alley)
    assert jackLoc(state) == alley["to"] and state["turn"] == "Police-1"

    _, commands = playUntil(player, lambda state, commands: bool(named(commands, "MoveJackCoach")))
    coach = first(commands, "MoveJackCoach")
    state = player.play(coach)
    secondLegs = player.commands()
    assert jackLoc(state) == coach["to"] and state["turn"] == "jack"  # the coach's second leg
    assert secondLegs and all(c["command"] == "MoveJackCoach" for c in secondLegs)
    state = player.play(secondLegs[0])
    assert jackLoc(state) == secondLegs[0]["to"] and state["turn"] == "Police-1"


def test_an_illegal_command_toasts_and_changes_nothing(player):
    state = player.state()
    here = jackLoc(state)
    nextTo = {c["to"] for c in named(player.commands(), "MoveJackNormal")}
    officer1 = state["night"]["current"]["police"][0]["node"]
    far = next(s.id for s in board.getAllSpots() if s.id not in nextTo | {here})
    refused = [
        {"command": "MoveJackNormal", "to": far},  # not a normal move from here
        {"command": "MovePolice", "officer": "Police-1", "to": officer1},  # Jack's turn
        {"command": "SkipDeclare"},  # not on his hideout
        {"command": "Fly"},
        {"command": "MoveJackNormal", "to": "nowhere"},
        {"command": "MoveJackNormal"},
        {"command": "PoliceSearch", "officer": "Police-9", "at": here},
        "junk",
    ]
    for command in refused:
        received = player.send("play", command)
        assert [r["name"] for r in received] == ["notify/toast"], command
        assert received[0]["args"][0].startswith("Not a legal move now: "), command
    assert player.state() == state
