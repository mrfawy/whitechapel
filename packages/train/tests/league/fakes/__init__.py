"""Fast stand-ins for the league's tests (packages/train/tests/league/): scripted
matches, scripted training, policies made once, and a league that uses them.
One class per file."""

from packages.train.tests.league.fakes.cached_policies import CachedPolicies
from packages.train.tests.league.fakes.fake_matches import FakeMatches
from packages.train.tests.league.fakes.fake_trainer import FakeTrainer
from packages.train.tests.league.fakes.scripted_league import ScriptedLeague
from packages.train.tests.league.fakes.traced_trainer import TracedTrainer

__all__ = ["CachedPolicies", "FakeMatches", "FakeTrainer", "ScriptedLeague", "TracedTrainer"]
