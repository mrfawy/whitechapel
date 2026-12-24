from dataclasses import dataclass
from pathlib import Path

from whitechapel.agents import makePolicy
from whitechapel.env.rl.side import Side
from whitechapel.env.rl.whitechapel_game import WhitechapelGame
from whitechapel.play import Session
from whitechapel.ui.client.client_mode import ClientMode
from whitechapel.ui.client.play_recorder import PlayRecorder


@dataclass(frozen=True)
class GameChoice:
    """The game the person opens: the mode, each side's policy spec (a bot's
    name or a checkpoint; a watched game needs both, an assisted side's
    suggests), the seed, and for a watched game whether trained policies take
    their likeliest action and whether it stops after night 1."""

    mode: ClientMode
    jack: str | None = None
    police: str | None = None
    seed: int | None = None
    greedy: bool = False
    singleNight: bool = False

    @property
    def title(self) -> str:
        return self.mode.title(self.jack, self.police)

    def newSession(self) -> Session:
        """A new game, its policies made afresh (a trained one samples from its own
        generator, so each game starts it anew, as the same seed replays the same game)."""
        game = WhitechapelGame()
        jack = self.jack if self.mode != ClientMode.police else None
        police = self.police if self.mode != ClientMode.jack else None
        jackPolicy = makePolicy(game, Side.jack, jack, greedy=self.greedy) if jack else None
        policePolicy = makePolicy(game, Side.police, police, greedy=self.greedy) if police else None
        seating = self.mode.seating(jackPolicy, policePolicy)
        singleNight = self.singleNight and self.mode == ClientMode.watch
        return Session(seating, self.seed, singleNight=singleNight)

    def recorder(self, folder: Path) -> PlayRecorder:
        """What records its games in `folder`, each side's player by its spec."""
        specs = {side: spec for side, spec in ((Side.jack, self.jack), (Side.police, self.police)) if spec}
        return PlayRecorder(specs, folder)
