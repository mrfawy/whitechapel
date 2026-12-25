"""The benchmark (train/benchmark/): its config per game, its log of
promotions and the active pool they make, an agent measured against its
side's active pool as a run's evaluation plays, both means, each score cached
beside its agent under the pool's fingerprint, fresh seeds."""

from datetime import datetime
from pathlib import Path

import pytest

from packages.train.tests.league.helpers import saveCheckpoint
from thoth.agents.checkpoint import Checkpoint
from thoth.agents.networks import NetworkSpec
from thoth.agents.paths import portable
from thoth.train import paths
from thoth.train.benchmark.active_pool import ActivePool
from thoth.train.benchmark.benchmark import Benchmark
from thoth.train.benchmark.benchmark_log import BenchmarkLog
from thoth.train.benchmark.benchmark_ruler import BenchmarkRuler
from thoth.train.benchmark.challenger import Challenger
from thoth.train.benchmark.promotion import Promotion
from thoth.train.matches import matches
from thoth.train.weighted_opponent import WeightedOpponent
from toychase.tictactoe_side import TicTacToeSide
from toychase.toy import GAME, TICTACTOE
from toychase.toy_side import ToySide

RUNNER_ANCHORS = (WeightedOpponent("greedy"), WeightedOpponent("random"))  # chasers a runner is measured against
CHASER_ANCHORS = (WeightedOpponent("random", 3.0), WeightedOpponent("greedy"))  # runners a chaser is measured against


@pytest.fixture(autouse=True)
def benchmarksInTmp(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "BENCHMARKS", tmp_path / "benchmarks")
    monkeypatch.setattr(paths, "BENCHMARK_RECORDS", tmp_path / "records")


def toyBenchmark(episode: str | None = None) -> Benchmark:
    anchors = {"runner": RUNNER_ANCHORS, "chaser": CHASER_ANCHORS}
    return Benchmark("toy", anchors, challengers=2, games=4, seed=3, freshSeed=9, episode=episode)


def ruler(played=matches.playJobs) -> BenchmarkRuler:
    return BenchmarkRuler(GAME, ActivePool.of(toyBenchmark()), 1, played)


class RecordedMatches:
    """The real matches, each job recorded."""

    def __init__(self):
        self.jobs = []

    def __call__(self, game, jobs, workers):
        self.jobs += jobs
        yield from matches.playJobs(game, jobs, 1)


def writeConfig(game: str, text: str) -> Path:
    path = Benchmark.path(game)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def promotion(challengers: dict[str, list[str]], source: str | None = None) -> Promotion:
    """A log record whose challengers are `challengers`, each a runner's or a chaser's agent by pool."""
    sides = {"runner": "chaser", "chaser": "runner"}  # a pool's challengers are the other side's
    chosen = {
        pool: tuple(Challenger(agent, sides[pool], 0.5, 0.01) for agent in agents)
        for pool, agents in challengers.items()
    }
    return Promotion(datetime(2026, 1, 1), source, chosen, dict.fromkeys(challengers, ()))


def test_a_benchmark_config_holds_each_populations_anchors_its_slots_games_seeds_and_episode():
    writeConfig(
        "toy",
        'challengers = 2\ngames = 4\nseed = 3\nfresh-seed = 9\nepisode = "short"\n'
        '[runner]\nanchors = ["greedy", "random"]\n[chaser]\nanchors = ["random:3", "greedy"]\n',
    )
    assert Benchmark.load(GAME) == toyBenchmark(episode="short")
    assert Benchmark.load(GAME).episodeOf(GAME) == "short" and toyBenchmark().episodeOf(GAME) == "full"


def test_a_benchmark_config_with_a_mistake_is_refused():
    writeConfig("toy", '[runner]\nanchors = ["greedy"]\n[chaser]\nanchors = ["random"]\nbudget = 3\n')
    with pytest.raises(ValueError, match="no such key: chaser-budget"):
        Benchmark.load(GAME)
    writeConfig("toy", '[runner]\nanchors = ["greedy"]\n')
    with pytest.raises(ValueError, match="chaser's pool has anchors"):
        Benchmark.load(GAME)
    writeConfig("toy", 'episode = "night"\n[runner]\nanchors = ["greedy"]\n[chaser]\nanchors = ["random"]\n')
    with pytest.raises(ValueError, match="toy has no episode 'night'"):
        Benchmark.load(GAME)


def test_with_an_empty_log_the_active_pool_is_the_anchors_alone():
    pool = ActivePool.of(toyBenchmark())
    assert pool.logRecord == 0 and pool.members(GAME, ToySide.runner) == RUNNER_ANCHORS


def test_the_active_pool_is_the_anchors_and_the_latest_records_challengers():
    log = BenchmarkLog("toy")
    assert log.append(promotion({"runner": ["a.pt"], "chaser": []}, source="league-1")) == 1
    assert log.append(promotion({"runner": ["b.pt", "c.pt"], "chaser": ["d.pt"]})) == 2
    pool = ActivePool.of(toyBenchmark())
    assert pool.logRecord == 2
    assert [member.spec for member in pool.members(GAME, ToySide.runner)] == ["greedy", "random", "b.pt", "c.pt"]
    assert pool.members(GAME, ToySide.chaser) == (*CHASER_ANCHORS, WeightedOpponent("d.pt"))
    assert log.promotions()[0].source == "league-1" and log.path == paths.BENCHMARK_RECORDS / "toy" / "log.jsonl"


def test_an_agent_plays_its_sides_pool_each_member_its_share_of_the_games_by_weight():
    played = RecordedMatches()
    score = ruler(played).score("greedy", ToySide.chaser)
    assert list(score.members) == ["random", "greedy"]  # by label, in the pool's order
    assert [record.games for record in score.members.values()] == [6, 2]  # 8 games, 3 to 1
    assert 0 <= score.estimate().value <= 1 and score.estimate().margin > 0
    assert {job.secondSpec for job in played.jobs} == {"greedy"} and score.agent == "greedy"


def test_a_symmetric_games_agent_plays_its_one_pool_from_both_seats():
    benchmark = Benchmark("tictactoe", {"cross": (WeightedOpponent("random"),)}, games=6)
    played = RecordedMatches()
    score = BenchmarkRuler(TICTACTOE, ActivePool.of(benchmark), 1, played).score("random", TicTacToeSide.nought)
    assert score.members["random"].games == 6
    assert {(job.firstSpec, job.secondSpec) for job in played.jobs} == {("random", "random")}
    assert sorted(job.games for job in played.jobs) == [3, 3]  # half its games from each seat


def test_a_score_reports_its_mean_over_the_whole_pool_and_over_the_anchors_alone():
    BenchmarkLog("toy").append(promotion({"runner": ["random"], "chaser": []}))  # a bot as a challenger
    with pytest.raises(ValueError, match="runner's pool has a label twice"):
        ruler().score("greedy", ToySide.runner)
    BenchmarkLog("toy").append(promotion({"runner": ["tracker"], "chaser": []}))
    score = ruler().score("greedy", ToySide.runner)
    assert list(score.members) == ["greedy", "random", "tracker"] and score.anchors == ("greedy", "random")
    anchors = score.members["greedy"] + score.members["random"]
    assert score.anchorsEstimate() == anchors.estimate()
    assert score.estimate() == (anchors + score.members["tracker"]).estimate()
    assert score.logRecord == 2 and "; pool of log record 2)" in score.line()
    assert score.line().startswith(f"pool {score.estimate().value:.1%} ±") and ", anchors " in score.line()


def test_a_score_is_measured_once_per_pool_and_kept_beside_its_agent(tmp_path):
    agent = saveCheckpoint(tmp_path / "run" / "last.pt", ToySide.runner)
    played = RecordedMatches()
    first = ruler(played).score(str(agent), ToySide.runner)
    measuredJobs = len(played.jobs)
    assert ruler(played).score(str(agent), ToySide.runner) == first and len(played.jobs) == measuredJobs
    fingerprint = ruler().pool.fingerprint(GAME, ToySide.runner, fresh=False)
    assert (tmp_path / "run" / f"last.benchmark-toy-{fingerprint}.json").exists() and first.agent == portable(agent)
    ruler().score("random", ToySide.runner)
    assert (paths.BENCHMARK_RECORDS / "toy" / f"runner-random.benchmark-toy-{fingerprint}.json").exists()


def test_a_promotion_that_changes_the_pool_misses_the_cache_and_the_score_is_measured_again(tmp_path):
    agent = str(saveCheckpoint(tmp_path / "run" / "last.pt", ToySide.runner))
    played = RecordedMatches()
    before = ruler(played).score(agent, ToySide.runner)
    measuredJobs = len(played.jobs)
    BenchmarkLog("toy").append(promotion({"runner": [], "chaser": ["league/deploy/runner.pt"]}))  # the chasers' pool
    assert ruler().cached(agent, ToySide.runner) == before  # the runners' pool is the same: kept
    BenchmarkLog("toy").append(promotion({"runner": ["tracker"], "chaser": ["league/deploy/runner.pt"]}))
    assert ruler().cached(agent, ToySide.runner) is None
    after = ruler(played).score(agent, ToySide.runner)
    assert len(played.jobs) > measuredJobs and list(after.members) == ["greedy", "random", "tracker"]
    assert after.anchorsEstimate().value == pytest.approx(before.estimate().value)  # the same games against them


def test_fresh_seeds_play_other_games_against_the_same_members_and_are_kept_apart():
    played = RecordedMatches()
    own = ruler(played).score("greedy", ToySide.chaser)
    ownSeeds = {job.seed for job in played.jobs}
    fresh = ruler(played).score("greedy", ToySide.chaser, fresh=True)
    freshSeeds = {job.seed for job in played.jobs} - ownSeeds
    assert freshSeeds and not freshSeeds & ownSeeds and list(fresh.members) == list(own.members)
    assert fresh.fresh and not own.fresh and fresh.pool != own.pool


def test_an_agent_is_measured_as_the_side_it_plays(tmp_path):
    agent = saveCheckpoint(tmp_path / "chaser.pt", ToySide.chaser)
    with pytest.raises(ValueError, match="plays chaser, not runner"):
        ruler().score(str(agent), ToySide.runner)


def test_a_score_lists_the_members_its_agent_trained_against(tmp_path):
    agent = tmp_path / "run" / "last.pt"
    meta = {"config": {"trainingOpponents": [{"spec": "random", "weight": 1.0}, {"spec": "tracker", "weight": 1.0}]}}
    Checkpoint.new(GAME, ToySide.runner, NetworkSpec.of("mlp", hidden=8), meta).save(agent)
    score = ruler().score(str(agent), ToySide.runner)
    assert score.trainedAgainst == ("random",) and "trained against random" in score.line()
