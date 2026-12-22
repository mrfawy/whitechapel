from packages.train.tests.league.fakes.cached_policies import CachedPolicies
from packages.train.tests.league.fakes.fake_matches import FakeMatches
from packages.train.tests.league.fakes.fake_trainer import FakeTrainer
from whitechapel.core.game import Game
from whitechapel.toy.toy import GAME
from whitechapel.train.league.league import League
from whitechapel.train.league.league_config import LeagueConfig
from whitechapel.train.league.league_workers import LeagueWorkers
from whitechapel.train.league.registry import Registry


class ScriptedLeague(League):
    """A League of `game` (the toy chase unless given) whose matches and
    training are scripted (`fakeMatches`, `fakeTrainer`) and that makes each
    player's policy once."""

    def __init__(
        self, config: LeagueConfig, registry: Registry, matches: FakeMatches, trainer: FakeTrainer, game: Game = GAME
    ):
        super().__init__(config, registry, game, LeagueWorkers(trainer, matches, CachedPolicies(game)))
        self.fakeMatches, self.fakeTrainer = matches, trainer
