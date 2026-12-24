from collections.abc import Callable, Mapping
from datetime import datetime
from pathlib import Path

from whitechapel.agents.paths import portable
from whitechapel.agents.spec import isCheckpoint
from whitechapel.env.fsm.game_mode import GameMode
from whitechapel.env.rl.episode import Episode
from whitechapel.env.rl.side import Side
from whitechapel.env.rl.whitechapel_game import WhitechapelGame
from whitechapel.play import Seat, Session
from whitechapel.telemetry.decision_row import DecisionRow
from whitechapel.telemetry.game_row import GameRow
from whitechapel.telemetry.trace import Trace
from whitechapel.telemetry.trace_files import gamesFile, writeTrace

HUMAN = "human"  # a person's seat, among a recorded game's players
STAMP = "%Y%m%d-%H%M%S"  # a recorded game's trace is named after the time it ended
GAME = 0  # a recorded game's number in its trace: one game per trace


class PlayRecorder:
    """The games played or watched in the client, each written as a trace of
    its own when it ends (doc/telemetry.md, the same minimal rows as a run's):
    the session's seed and episode, its players (each seat's policy spec, a
    checkpoint relative to the root, or "human" for a person's seat), each
    decision's side and action id (Session.decisions, TurnView's ids), and the
    winner. The trace is <folder>/<YYYYMMDD-HHMMSS> (both files), its game
    numbered 0; a game left unfinished leaves nothing, and a session is
    written once, the first time it is over.

    Only a game the engine plays as the RL env plays it is recorded, so that
    it replays through the env and in a session: none with a mirrored seat (a
    mirrored Jack is unknown to the engine, and a mirrored side's nights are
    set up at the board, not from the seed)."""

    def __init__(self, specs: Mapping[Side, str], folder: Path, clock: Callable[[], datetime] = datetime.now):
        self.specs, self.folder, self.clock = dict(specs), folder, clock
        self.written: Session | None = None  # the session last written: each is written once

    def ended(self, session: Session) -> Path | None:
        """The session's game written as a trace if it has just ended (and can
        be replayed); the trace's base path, or None when nothing was written."""
        if not session.over or session is self.written or session.seating.mode != GameMode.simulated:
            return None
        self.written = session
        base = self._base()
        writeTrace(traceOf(session, self.players(session), base.name), base)
        return base

    def players(self, session: Session) -> dict[str, str]:
        """Each side's player, by the side's name: its policy's spec, or "human"."""
        return {side.value: self._player(session.seating.seat(side), side) for side in Side}

    def _player(self, seat: Seat, side: Side) -> str:
        if seat == Seat.human:
            return HUMAN
        spec = self.specs.get(side)
        if spec is None:
            raise ValueError(f"{side.value}'s policy seat has no spec to record")
        return portable(spec) if isCheckpoint(spec) else spec

    def _base(self) -> Path:
        """The new trace's base path: the time, and a number after it if a trace already has that name."""
        stamp = self.clock().strftime(STAMP)
        base, number = self.folder / stamp, 2
        while gamesFile(base).exists():
            base, number = self.folder / f"{stamp}-{number}", number + 1
        return base


def traceOf(session: Session, players: Mapping[str, str], name: str) -> Trace:
    """A finished session's game as a trace named `name`: one game, numbered 0;
    ValueError for a game not over, or a move not in TurnView's terms."""
    outcome = session.outcome
    if outcome is None:
        raise ValueError("a game is recorded once it is over")
    episode = Episode.night if session.singleNight else Episode.game
    winner = Side.jack if outcome.jackWon else Side.police
    trace = Trace.of(name, WhitechapelGame())
    row = GameRow(name, GAME, session.seed, episode.value, dict(players), winner.value)
    trace.add(row, [_decision(step, side, action) for step, (side, action) in enumerate(session.decisions)])
    return trace


def _decision(step: int, side: Side, action: int | None) -> DecisionRow:
    if action is None:
        raise ValueError(f"move {step} of the game is no action of TurnView's: a mirrored side's, not recordable")
    return DecisionRow(GAME, step, side.value, action)
