import logging

from whitechapel.core.game import Game
from whitechapel.core.population import population
from whitechapel.train.league import match_seeds
from whitechapel.train.league.league_config import LeagueConfig
from whitechapel.train.league.models import BestResponse
from whitechapel.train.league.registry import Registry
from whitechapel.train.matches.match_player import MatchPlayer
from whitechapel.train.matches.matchup import Matchup
from whitechapel.train.matches.paired_test import PairedTest

log = logging.getLogger(__name__)


class RunJudge:
    """A finished run's verdict (doc/rl-review.md R6.4): did its training help?
    Its end network against its start network, on the same games against the
    run's opponents, each with its share of the run's games, by the paired
    rule; recorded on the run. Its games aren't league matches: the start
    network may be no player of the league."""

    def __init__(self, config: LeagueConfig, registry: Registry, game: Game, playMatches: MatchPlayer):
        self.config, self.registry, self.game, self.playMatches = config, registry, game, playMatches

    def judge(self, response: BestResponse) -> None:
        """The run's verdict, unless it is on record (or the run hasn't finished)."""
        if response.path is None or response.result is not None:
            return
        opponents = self.registry.generations.opponents(response.id)
        specs = tuple(self.registry.players.player(playerId).spec for playerId in opponents)
        matchup = Matchup(
            population(self.game, response.population),
            response.path,
            response.init,
            specs,
            tuple(opponents.values()),
            match_seeds.runSeed(response.id),
        )
        answer = PairedTest(self.config.runRule, self.config.envs, self.playMatches).run(self.game, matchup)
        self.registry.generations.recordRunVerdict(response.id, answer)
        log.info(
            f"generation {response.generationId}: {response.population} {response.role.value} {response.run}, "
            f"its end against its start: {answer.line()}"
        )
