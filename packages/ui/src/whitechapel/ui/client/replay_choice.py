from dataclasses import dataclass
from pathlib import Path

from whitechapel.env.rl.episode import Episode
from whitechapel.env.rl.side import Side
from whitechapel.env.rl.whitechapel_game import WhitechapelGame
from whitechapel.play import Seating, Session
from whitechapel.telemetry.game_row import GameRow
from whitechapel.telemetry.player_spec import shortSpec
from whitechapel.telemetry.recorded_policy import RecordedPolicy
from whitechapel.telemetry.replay import checkVersion
from whitechapel.telemetry.trace import Trace
from whitechapel.telemetry.trace_files import baseOf, readTrace


@dataclass(frozen=True)
class ReplayChoice:
    """A traced game the person watches again (`--replay`, `--game`,
    doc/telemetry.md "Replay in the UI"): a watched game whose seats play the
    trace's recorded moves (RecordedPolicy), from the game's recorded seed,
    its episode the session's single night or whole game. The rest is
    watching: pause, step, undo and redo, the belief on the board."""

    trace: Trace
    game: GameRow
    singleNight: bool

    @classmethod
    def load(cls, path: Path, number: int) -> "ReplayChoice":
        """Game `number` of the trace at `path` (its base path or either of its
        files); ValueError for a trace this code doesn't play the same (another
        game, another version of Whitechapel's) or a game it doesn't have."""
        trace = readTrace(baseOf(path))
        checkVersion(WhitechapelGame(), trace)
        row = trace.gameNumbered(number)
        return cls(trace, row, Episode(row.episode).singleNight)

    @property
    def title(self) -> str:
        jack, police = (shortSpec(self.game.players.get(side.value, "")) for side in (Side.jack, Side.police))
        return f"replay {self.trace.name}, game {self.game.game}: {jack} vs {police}"

    def newSession(self) -> Session:
        """The game from its start, its recorded moves played again from the first."""
        seating = Seating.watch(
            RecordedPolicy(Side.jack, self.trace, self.game), RecordedPolicy(Side.police, self.trace, self.game)
        )
        return Session(seating, self.game.seed, singleNight=self.singleNight)

    def recorder(self, folder: Path) -> None:
        """None: a replay is a game already traced, never recorded again."""
        return
