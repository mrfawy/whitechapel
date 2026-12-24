from dataclasses import dataclass

from whitechapel.telemetry.game_row import GameRow


@dataclass(frozen=True)
class GameFilter:
    """Which of a trace's games the `traces` command lists (`--winner`,
    `--player`): those won by `winner`, and those where some side's player
    spec contains `player`; None keeps every game."""

    winner: str | None = None
    player: str | None = None

    @property
    def filters(self) -> bool:
        """Whether it leaves any game out."""
        return self.winner is not None or self.player is not None

    def keeps(self, game: GameRow) -> bool:
        if self.winner is not None and game.winner != self.winner:
            return False
        return self.player is None or any(self.player in spec for spec in game.players.values())
