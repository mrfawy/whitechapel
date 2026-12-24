from collections.abc import Sequence
from dataclasses import dataclass, field, replace

from whitechapel.core.game import Game
from whitechapel.telemetry.decision_row import DecisionRow
from whitechapel.telemetry.game_row import GameRow


@dataclass
class Trace:
    """A trace's rows: its finished games and their decisions, numbered from 0
    in the order they finished, and the game they are of (its name and its
    `Game.version`, which a replay checks). A recorder adds each game as it
    ends; whoever owns the recorder replaces its trace with a new one to start
    another (a run's evaluation: one per evaluation, in every test env)."""

    name: str
    game: str
    gameVersion: int
    games: list[GameRow] = field(default_factory=list)
    decisions: list[DecisionRow] = field(default_factory=list)

    @classmethod
    def of(cls, name: str, game: Game) -> "Trace":
        """A new, empty trace of `game`'s games."""
        return cls(name, game.name, game.version)

    @property
    def nextGame(self) -> int:
        """The number the next game added takes."""
        return len(self.games)

    def add(self, game: GameRow, decisions: Sequence[DecisionRow]) -> None:
        """A finished game and its decisions, numbered `nextGame`."""
        if game.game != self.nextGame or any(d.game != game.game for d in decisions):
            raise ValueError(f"game {game.game} and its decisions don't follow the trace's {self.nextGame} games")
        self.games.append(game)
        self.decisions.extend(decisions)

    def gameNumbered(self, number: int) -> GameRow:
        """The game of that number; ValueError for a number the trace has no game of."""
        if not 0 <= number < len(self.games):
            games = len(self.games)
            raise ValueError(f"trace {self.name} has {games} games, numbered from 0: there is no game {number}")
        return self.games[number]

    def decisionsOf(self, game: GameRow) -> list[DecisionRow]:
        """The game's decisions, in their order."""
        return sorted((d for d in self.decisions if d.game == game.game), key=lambda d: d.step)

    @classmethod
    def joined(cls, name: str, traces: Sequence["Trace"]) -> "Trace":
        """One trace named `name` of the games of `traces` (each test env's), in
        their order, numbered again from 0; ValueError for traces of different games."""
        kinds = {(trace.game, trace.gameVersion) for trace in traces}
        if len(kinds) != 1:
            raise ValueError(f"one trace is of one game, not {sorted(kinds)}")
        whole = cls(name, traces[0].game, traces[0].gameVersion)
        for trace in traces:
            offset = whole.nextGame
            whole.games.extend(replace(game, trace=name, game=game.game + offset) for game in trace.games)
            whole.decisions.extend(replace(d, game=d.game + offset) for d in trace.decisions)
        return whole
