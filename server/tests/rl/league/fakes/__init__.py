"""Fast stand-ins for the league's tests (tests/rl/league/): scripted matches,
scripted training, policies made once, and a league that uses them. One class
per file."""

from tests.rl.league.fakes.cached_policies import CachedPolicies
from tests.rl.league.fakes.fake_matches import FakeMatches
from tests.rl.league.fakes.fake_trainer import FakeTrainer
from tests.rl.league.fakes.scripted_league import ScriptedLeague
from tests.rl.league.fakes.specs import specOf

__all__ = ["CachedPolicies", "FakeMatches", "FakeTrainer", "ScriptedLeague", "specOf"]
