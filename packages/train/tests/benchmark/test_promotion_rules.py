"""A promotion's rules (train/benchmark/promotion_rules.py), on fixed scores:
due above the threshold, adding the kept agents at least as strong as the
pool's strongest member, retiring only the members every measured agent beats."""

import pytest

from thoth.core.side import Side
from thoth.train import paths
from thoth.train.benchmark.benchmark import Benchmark
from thoth.train.benchmark.benchmark_ruler import BenchmarkRuler
from thoth.train.benchmark.benchmark_score import BenchmarkScore
from thoth.train.benchmark.promotion_rules import PromotionRules
from thoth.train.weighted_opponent import WeightedOpponent
from thoth.train.win_record import WinRecord
from toychase.toy import GAME
from toychase.toy_side import ToySide

GAMES = 400  # each member's, in the fixed scores: enough to tell 10 points apart
RUNNER, CHASER = ToySide.runner, ToySide.chaser
BENCHMARK = Benchmark(
    "toy",
    1,
    {"runner": (WeightedOpponent("greedy"), WeightedOpponent("random")), "chaser": (WeightedOpponent("random"),)},
)


@pytest.fixture
def ruler(tmp_path, monkeypatch) -> BenchmarkRuler:
    monkeypatch.setattr(paths, "BOT_SCORES", tmp_path / "scores")
    return BenchmarkRuler(GAME, BENCHMARK, 1)


def scored(ruler: BenchmarkRuler, agent: str, side: Side, rates: dict[str, float], *, fresh: bool = False) -> str:
    """`agent`'s score as `side` fixed in its cache, each member's rate given; the agent."""
    members = {label: WinRecord(rate * GAMES, GAMES) for label, rate in rates.items()}
    BenchmarkScore(agent, side.value, 1, fresh, members).save(ruler.scoreFile(agent, side, fresh=fresh))
    return agent


def runnerAgent(ruler: BenchmarkRuler, tmp_path, name: str, greedy: float, random: float) -> str:
    """A runner agent scored against the runner's pool (on fresh seeds too)."""
    agent = str(tmp_path / f"{name}.pt")
    scored(ruler, agent, RUNNER, {"greedy": greedy, "random": random}, fresh=True)
    return scored(ruler, agent, RUNNER, {"greedy": greedy, "random": random})


def chaserAgent(ruler: BenchmarkRuler, tmp_path, name: str, rate: float) -> str:
    """A chaser agent scored against the chaser's pool (on fresh seeds too)."""
    agent = str(tmp_path / f"{name}.pt")
    scored(ruler, agent, CHASER, {"random": rate}, fresh=True)
    return scored(ruler, agent, CHASER, {"random": rate})


def test_a_promotion_is_due_only_once_a_kept_best_scores_above_the_threshold(ruler, tmp_path):
    good = runnerAgent(ruler, tmp_path, "good", 0.7, 0.75)
    better = runnerAgent(ruler, tmp_path, "better", 0.85, 0.9)
    rules = PromotionRules(ruler, 0.8)
    scored(ruler, "greedy", CHASER, {"random": 0.5})
    scored(ruler, "random", CHASER, {"random": 0.1})
    assert not rules.proposal({"runner": [good]}, {"runner": [good]}).due
    proposal = rules.proposal({"runner": [good, better]}, {"runner": [good, better]})
    assert proposal.due and [pool.due for pool in proposal.pools] == [True, False]
    assert "chaser: no kept agent yet" in proposal.text()


def test_a_promotion_adds_the_kept_agents_at_least_as_strong_as_the_pools_strongest_member(ruler, tmp_path):
    best = runnerAgent(ruler, tmp_path, "best", 0.85, 0.95)
    scored(ruler, "greedy", CHASER, {"random": 0.6})  # the runner pool's strongest, as a chaser
    scored(ruler, "random", CHASER, {"random": 0.1})
    strong = chaserAgent(ruler, tmp_path, "strong", 0.58)  # within noise of the strongest: as strong
    weak = chaserAgent(ruler, tmp_path, "weak", 0.3)  # clearly below it
    proposal = PromotionRules(ruler, 0.8).proposal({"runner": [best], "chaser": [strong, weak]}, {"runner": [best]})
    runner = proposal.pools[0]
    assert runner.strongest is not None and runner.strongest.agent == "greedy"
    assert [candidate.score.agent for candidate in runner.additions] == [strong]
    assert runner.additions[0].fresh.fresh  # shown on fresh seeds too
    assert proposal.approval() == f"benchmark --game toy promote --add {strong} --retire greedy random"


def test_a_promotion_retires_only_the_members_every_measured_agent_beats(ruler, tmp_path):
    first = runnerAgent(ruler, tmp_path, "first", 0.5, 0.9)
    best = runnerAgent(ruler, tmp_path, "best", 0.9, 0.95)
    scored(ruler, "greedy", CHASER, {"random": 0.6})
    scored(ruler, "random", CHASER, {"random": 0.1})
    proposal = PromotionRules(ruler, 0.8).proposal({"runner": [best]}, {"runner": [first, best]})
    assert proposal.pools[0].retirements == ("random",)  # greedy: the first only draws with it
    assert proposal.pools[0].additions == () and proposal.approval() is None  # no kept chaser to add
