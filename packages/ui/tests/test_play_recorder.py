"""Games played or watched in the client, recorded as traces when they end
(ui/client/play_recorder.py, the client's --record), without a window: a
recorded game replays through the env (telemetry's replay) and in a session
(RecordedPolicy) to the same commands and winner."""

import random
from datetime import datetime
from pathlib import Path

import pytest

from thoth.agents import makePolicy
from thoth.core.testing.bounded import steps
from thoth.core.testing.present import present
from thoth.telemetry.game_row import GameRow
from thoth.telemetry.recorded_policy import RecordedPolicy
from thoth.telemetry.replay import checkVersion, replayIn
from thoth.telemetry.trace import Trace
from thoth.telemetry.trace_files import gamesFile, readTrace, traceBases
from whitechapel.env.commands.command import Command
from whitechapel.env.rl.env import MAX_STEPS
from whitechapel.env.rl.episode import Episode
from whitechapel.env.rl.side import Side
from whitechapel.env.rl.whitechapel_game import WhitechapelGame
from whitechapel.play import Seating, Session
from whitechapel.play.testing.sessions import advance
from whitechapel.ui.client.__main__ import chosen, parseArgs
from whitechapel.ui.client.controller import Controller
from whitechapel.ui.client.key_bindings import KeyBindings
from whitechapel.ui.client.play_recorder import HUMAN, PlayRecorder

GAME = WhitechapelGame()
BOTS = {Side.jack: "evasive", Side.police: "heuristic"}
ENDED = datetime(2026, 12, 24, 18, 30, 5)  # when the test's games end


def recorder(folder: Path) -> PlayRecorder:
    return PlayRecorder(BOTS, folder, clock=lambda: ENDED)


def seatedBots() -> Seating:
    """The bots, each in its side's policy seat."""
    return Seating.watch(*(makePolicy(GAME, side, BOTS[side]) for side in (Side.jack, Side.police)))


def watched(seed: int, *, singleNight: bool) -> Session:
    """The bots' game, watched to its end."""
    session = Session(seatedBots(), seed, singleNight=singleNight)
    advance(session, limit=MAX_STEPS + 1)
    return session


def hotseat(seed: int) -> Session:
    """A night two people play at the tool, each move a legal one drawn from `seed`."""
    session, draw = Session(Seating.hotseat(), seed, singleNight=True), random.Random(seed)
    for _ in steps(MAX_STEPS + 1):
        if session.over:
            break
        legal = session.view.legalCommands()
        assert session.play(legal[draw.choice(sorted(legal))]) == []
    return session


def envCommands(trace: Trace) -> tuple[list[Command], str]:
    """The trace's game replayed through the env: the command it applied at each decision, and its winner."""
    [row] = trace.games
    applied = [env.view.legalCommands()[decision.action] for env, decision in _decided(trace, row)]
    return applied, row.winner


def _decided(trace: Trace, row: GameRow):
    """The env at each recorded decision, telemetry's replay of the game (its version checked), with the decision."""
    checkVersion(GAME, trace)
    return zip(replayIn(GAME.env(row.episode, frozenset()), trace, row), trace.decisionsOf(row), strict=True)


def sessionReplay(trace: Trace) -> Session:
    """The trace's game watched in a session, its recorded moves in each seat."""
    [row] = trace.games
    seats = (RecordedPolicy(Side.jack, trace, row), RecordedPolicy(Side.police, trace, row))
    session = Session(Seating.watch(*seats), row.seed, singleNight=Episode(row.episode).singleNight)
    advance(session, limit=MAX_STEPS + 1)
    return session


def winnerOf(session: Session) -> str:
    return (Side.jack if present(session.outcome).jackWon else Side.police).value


@pytest.mark.parametrize(("seed", "singleNight"), [(3, True), (5, True), (8, False)])
def test_a_recorded_game_replays_through_the_env_and_in_a_session_to_the_same_commands_and_winner(
    tmp_path, seed, singleNight
):
    session = watched(seed, singleNight=singleNight)
    base = present(recorder(tmp_path).ended(session))
    assert base == tmp_path / "20261224-183005"
    trace = readTrace(base)
    [row] = trace.games
    assert (row.game, row.seed, row.players) == (0, seed, {"jack": "evasive", "police": "heuristic"})
    assert row.episode == (Episode.night if singleNight else Episode.game).value
    applied, winner = envCommands(trace)
    assert applied == session.history and winner == winnerOf(session)
    again = sessionReplay(trace)
    assert again.history == session.history and winnerOf(again) == winner


def test_a_persons_seat_is_recorded_as_human(tmp_path):
    session = hotseat(4)
    trace = readTrace(present(recorder(tmp_path).ended(session)))
    assert trace.games[0].players == {"jack": HUMAN, "police": HUMAN}
    assert envCommands(trace)[0] == session.history


def test_a_game_is_written_once_when_it_ends_and_an_unfinished_one_leaves_nothing(tmp_path):
    record = recorder(tmp_path)
    going = Session(seatedBots(), 3)
    advance(going, limit=5)
    assert record.ended(going) is None and traceBases(tmp_path) == []
    session = watched(3, singleNight=True)
    assert record.ended(session) is not None
    assert record.ended(session) is None  # written already
    second = record.ended(watched(5, singleNight=True))  # another game ending in the same second
    assert present(second).name == "20261224-183005-2" and len(traceBases(tmp_path)) == 2


def test_a_game_with_a_mirrored_seat_is_not_recorded(tmp_path):
    session = Session(Seating.assistPolice(), seed=3)  # Jack's moves are at the board: the env can't replay them
    assert recorder(tmp_path).ended(session) is None


def test_the_client_records_a_watched_game_when_it_ends_unless_told_not_to(tmp_path):
    controller = Controller(newWatch, KeyBindings.load(), delay=0, clock=lambda: 0.0, recorder=recorder(tmp_path))
    for _ in steps(MAX_STEPS + 2):
        controller.tick()
        if controller.session.over and controller.messages:
            break
    assert gamesFile(tmp_path / "20261224-183005").exists()
    assert controller.messages[0].text == f"Recorded: {tmp_path / '20261224-183005'}"
    assert parseArgs([]).record and not parseArgs(["--no-record"]).record


def test_a_replay_is_never_recorded(tmp_path):
    base = present(recorder(tmp_path).ended(watched(3, singleNight=True)))
    choice = chosen(parseArgs(["--replay", str(base), "--game", "0"]))
    assert choice.recorder(tmp_path) is None


def newWatch() -> Session:
    """A new night of the bots to watch in the client, seed 3."""
    return Session(seatedBots(), 3, singleNight=True)
