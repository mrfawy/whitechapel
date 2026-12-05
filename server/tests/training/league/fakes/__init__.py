"""Fast stand-ins for the league's tests (tests/training/league/): scripted
matches, scripted training, policies made once, and a league that uses them.
One class per file."""

from tests.training.league.fakes.cached_policies import CachedPolicies
from tests.training.league.fakes.fake_matches import FakeMatches
from tests.training.league.fakes.fake_trainer import FakeTrainer
from tests.training.league.fakes.scripted_league import ScriptedLeague
from tests.training.league.fakes.specs import specOf

__all__ = ["CachedPolicies", "FakeMatches", "FakeTrainer", "ScriptedLeague", "specOf"]
