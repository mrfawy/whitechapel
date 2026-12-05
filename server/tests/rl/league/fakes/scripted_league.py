from rl.whitechapel_game import WhitechapelGame
from tests.rl.league.fakes.cached_policies import CachedPolicies
from tests.rl.league.fakes.fake_matches import FakeMatches
from tests.rl.league.fakes.fake_trainer import FakeTrainer
from training.league.league import League
from training.league.league_config import LeagueConfig
from training.league.registry import Registry


class ScriptedLeague(League):
    """A League of Whitechapel whose matches and training are scripted
    (`fakeMatches`, `fakeTrainer`) and that makes each player's policy once."""

    def __init__(self, config: LeagueConfig, registry: Registry, matches: FakeMatches, trainer: FakeTrainer):
        game = WhitechapelGame()
        super().__init__(config, registry, game, trainer=trainer, playMatches=matches, makePolicy=CachedPolicies())
        self.fakeMatches, self.fakeTrainer = matches, trainer
