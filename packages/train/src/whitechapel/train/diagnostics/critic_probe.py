"""Can a position predict how the game goes, or is our critic the limit?
(doc/diagnostics.md, "critic explains")

The network (a checkpoint) plays its population's seats in turn against its
opponents; at each of its decisions the probe keeps the observation, the
network's own critic's value, and the returns that followed: everything to the
end, the outcome alone, and everything to the end of the stretch of play (the
game's shapingRestarts: Whitechapel's night). A fresh critic of the network's
shape then trains on the decisions of the first four fifths of the games, a few
epochs per return, and the probe reports the best share of the held-out games'
returns it explains, next to the network's own critic's. A fresh critic that
explains much more than the own one: the critic's training is the limit. One
that explains little too: a position says little about how the game goes.

    python -m whitechapel.train.diagnostics.critic_probe --game whitechapel --population player.police \\
        --network training/checkpoints/<run>/last.pt --opponents <jack spec> ... [--weights ...] --games 160
"""

import argparse
import functools

from whitechapel.agents import isCheckpoint
from whitechapel.agents.checkpoint import Checkpoint
from whitechapel.agents.networks import NetworkSpec
from whitechapel.core.config_arguments import parseWithConfig
from whitechapel.core.game import Game
from whitechapel.train.diagnostics.critic_decisions import CriticDecisions
from whitechapel.train.diagnostics.critic_job import CriticJob
from whitechapel.train.diagnostics.critic_recorder import recordCriticGame
from whitechapel.train.diagnostics.critic_result import CriticResult
from whitechapel.train.diagnostics.explained_share import explainedShare
from whitechapel.train.diagnostics.fresh_critic import FreshCritic
from whitechapel.train.diagnostics.probe_options import addProbeOptions, probeGamesOf
from whitechapel.train.diagnostics.return_target import ReturnTarget
from whitechapel.train.game_option import gameOf

GAMES = 100
EPOCHS = 8
HELD_OUT = 5  # one game in this many, the last ones, is held out
MINIMUM_GAMES = 2  # one to train on, one to hold out


class CriticProbe:
    """Plays a CriticJob's games and finds its CriticResult."""

    def __init__(self, game: Game, job: CriticJob):
        if not isCheckpoint(job.games.player):
            raise ValueError(f"the critic probe probes a network (a checkpoint), not {job.games.player}")
        if job.games.games < MINIMUM_GAMES:
            raise ValueError(
                f"the critic probe needs {MINIMUM_GAMES} games or more: some to train on, some to hold out"
            )
        self.game, self.job = game, job

    def run(self, workers: int) -> CriticResult:
        games = self.job.games
        played = games.played(functools.partial(recordCriticGame, self.game, games.player), workers)
        recorded = [game for game in played if game.decisions]  # a game can end before the network's seat moves
        if len(recorded) < MINIMUM_GAMES:
            raise ValueError(f"the network decided in {len(recorded)} of {len(played)} games: too few to train on")
        heldOutGames = max(1, len(recorded) // HELD_OUT)
        training = CriticDecisions.of(recorded[:-heldOutGames])
        heldOut = CriticDecisions.of(recorded[-heldOutGames:])
        network = Checkpoint.load(games.player).network
        return CriticResult(
            population=games.population.name,
            games=len(played),
            heldOutGames=heldOutGames,
            trainingDecisions=len(training),
            heldOutDecisions=len(heldOut),
            epochs=self.job.epochs,
            fresh={target: self._fresh(network, training, heldOut, target) for target in ReturnTarget},
            own={target: explainedShare(heldOut.values, heldOut.returns[target]) for target in ReturnTarget},
        )

    def _fresh(
        self, network: NetworkSpec, training: CriticDecisions, heldOut: CriticDecisions, target: ReturnTarget
    ) -> float | None:
        """The best share of the held-out returns a fresh critic explains, over its epochs."""
        critic = FreshCritic(self.game, self.job.games.population, network, self.job.games.seed)
        shares = []
        for _ in range(self.job.epochs):
            critic.trainEpoch(training, target)
            shares.append(explainedShare(critic.values(heldOut), heldOut.returns[target]))
        known = [share for share in shares if share is not None]
        return max(known) if known else None


def parseArgs(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    addProbeOptions(parser, GAMES)
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="a fresh critic's epochs for each return")
    return parseWithConfig(parser, argv)


def main(argv: list[str] | None = None) -> None:
    game = gameOf(argv, __doc__)
    args = parseArgs(argv)
    try:
        result = CriticProbe(game, CriticJob(probeGamesOf(game, args), args.epochs)).run(args.workers)
    except ValueError as e:
        raise SystemExit(str(e)) from e
    print(result.report())


if __name__ == "__main__":
    main()
