from packages.train.tests.league.fakes.cached_policies import CachedPolicies
from packages.train.tests.league.fakes.fake_matches import FakeMatches
from packages.train.tests.league.fakes.fake_trainer import FakeTrainer
from thoth.train.league.league import League
from thoth.train.league.league_config import LeagueConfig
from thoth.train.league.league_workers import LeagueWorkers
from thoth.train.league.registry import Registry
from toychase.toy import GAME


class ScriptedLeague(League):
    """A League of the toy game whose matches and training are scripted
    (`fakeMatches`, `fakeTrainer`) and that makes each player's policy once."""

    def __init__(self, config: LeagueConfig, registry: Registry, matches: FakeMatches, trainer: FakeTrainer):
        trainer.matches = matches  # a run's last evaluation is the league's games too
        super().__init__(config, registry, GAME, LeagueWorkers(trainer, matches, CachedPolicies()))
        self.fakeMatches, self.fakeTrainer = matches, trainer
