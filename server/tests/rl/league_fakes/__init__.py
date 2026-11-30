"""Fast stand-ins for the league's tests (tests/rl/test_league.py): scripted
matches, scripted training, policies made once, and a fixed-action policy.
One class per file."""

from tests.rl.league_fakes.cached_policies import CachedPolicies
from tests.rl.league_fakes.fake_matches import FakeMatches
from tests.rl.league_fakes.fake_trainer import FakeTrainer
from tests.rl.league_fakes.fixed_policy import FixedPolicy
from tests.rl.league_fakes.specs import specOf

__all__ = ["CachedPolicies", "FakeMatches", "FakeTrainer", "FixedPolicy", "specOf"]
