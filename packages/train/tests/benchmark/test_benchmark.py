"""The benchmark (train/benchmark/): its file per version, an agent measured
against its side's pool as a run's evaluation plays, each score cached beside
its agent, fresh seeds, and the next version a promotion writes."""

from pathlib import Path

import pytest

from packages.train.tests.league.helpers import saveCheckpoint
from thoth.agents.checkpoint import Checkpoint
from thoth.agents.networks import NetworkSpec
from thoth.agents.paths import portable
from thoth.train import paths
from thoth.train.benchmark.benchmark import Benchmark
from thoth.train.benchmark.benchmark_ruler import BenchmarkRuler
from thoth.train.matches import matches
from thoth.train.weighted_opponent import WeightedOpponent
from toychase.tictactoe_side import TicTacToeSide
from toychase.toy import GAME, TICTACTOE
from toychase.toy_side import ToySide

RUNNER_POOL = (WeightedOpponent("greedy"), WeightedOpponent("random"))  # chasers a runner is measured against
CHASER_POOL = (WeightedOpponent("random", 3.0), WeightedOpponent("greedy"))  # runners a chaser is measured against


@pytest.fixture(autouse=True)
def benchmarksInTmp(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "BENCHMARKS", tmp_path / "benchmarks")
    monkeypatch.setattr(paths, "BOT_SCORES", tmp_path / "scores")


def toyBenchmark(episode: str | None = None) -> Benchmark:
    return Benchmark(
        "toy", 1, {"runner": RUNNER_POOL, "chaser": CHASER_POOL}, games=4, seed=3, freshSeed=9, episode=episode
    )


class RecordedMatches:
    """The real matches, each job recorded."""

    def __init__(self):
        self.jobs = []

    def __call__(self, game, jobs, workers):
        self.jobs += jobs
        yield from matches.playJobs(game, jobs, 1)


def writeFile(game: str, version: int, text: str) -> Path:
    path = Benchmark.path(game, version)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def test_a_benchmark_file_holds_each_populations_pool_its_games_seeds_and_episode():
    writeFile(
        "toy",
        1,
        'games = 4\nseed = 3\nfresh-seed = 9\nepisode = "short"\n'
        '[runner]\npool = ["greedy", "random"]\n[chaser]\npool = ["random:3", "greedy"]\n',
    )
    assert Benchmark.load(GAME, 1) == toyBenchmark(episode="short")
    assert Benchmark.load(GAME, 1).episodeOf(GAME) == "short" and toyBenchmark().episodeOf(GAME) == "full"


def test_a_benchmark_file_with_a_mistake_is_refused():
    writeFile("toy", 1, '[runner]\npool = ["greedy"]\n[chaser]\npool = ["random"]\nbudget = 3\n')
    with pytest.raises(ValueError, match="no such key: chaser-budget"):
        Benchmark.load(GAME, 1)
    writeFile("toy", 2, '[runner]\npool = ["greedy"]\n')
    with pytest.raises(ValueError, match="chaser's pool has members"):
        Benchmark.load(GAME, 2)
    writeFile("toy", 3, 'episode = "night"\n[runner]\npool = ["greedy"]\n[chaser]\npool = ["random"]\n')
    with pytest.raises(ValueError, match="toy has no episode 'night'"):
        Benchmark.load(GAME, 3)


def test_an_agent_plays_its_sides_pool_each_member_its_share_of_the_games_by_weight():
    played = RecordedMatches()
    score = BenchmarkRuler(GAME, toyBenchmark(), 1, played).score("greedy", ToySide.chaser)
    assert list(score.members) == ["random", "greedy"]  # by label, in the pool's order
    assert [record.games for record in score.members.values()] == [6, 2]  # 8 games, 3 to 1
    assert score.total.games == 8 and 0 <= score.estimate().value <= 1 and score.estimate().margin > 0
    assert {job.secondSpec for job in played.jobs} == {"greedy"} and score.agent == "greedy"


def test_a_symmetric_games_agent_plays_its_one_pool_from_both_seats():
    benchmark = Benchmark("tictactoe", 1, {"cross": (WeightedOpponent("random"),)}, games=6)
    played = RecordedMatches()
    score = BenchmarkRuler(TICTACTOE, benchmark, 1, played).score("random", TicTacToeSide.nought)
    assert score.members["random"].games == 6
    assert {(job.firstSpec, job.secondSpec) for job in played.jobs} == {("random", "random")}
    assert sorted(job.games for job in played.jobs) == [3, 3]  # half its games from each seat


def test_a_score_is_measured_once_per_version_and_kept_beside_its_agent(tmp_path):
    agent = saveCheckpoint(tmp_path / "run" / "last.pt", ToySide.runner)
    played = RecordedMatches()
    ruler = BenchmarkRuler(GAME, toyBenchmark(), 1, played)
    assert ruler.cached(str(agent), ToySide.runner) is None
    first = ruler.score(str(agent), ToySide.runner)
    measuredJobs = len(played.jobs)
    assert ruler.score(str(agent), ToySide.runner) == first and len(played.jobs) == measuredJobs  # not played again
    assert (tmp_path / "run" / "last.benchmark-toy-v1.json").exists() and first.agent == portable(agent)
    bot = ruler.score("random", ToySide.runner)
    assert (tmp_path / "scores" / "toy" / "runner-random.benchmark-toy-v1.json").exists() and bot.agent == "random"


def test_fresh_seeds_play_other_games_against_the_same_members_and_are_kept_apart(tmp_path):
    played = RecordedMatches()
    ruler = BenchmarkRuler(GAME, toyBenchmark(), 1, played)
    own = ruler.score("greedy", ToySide.chaser)
    ownSeeds = {job.seed for job in played.jobs}
    fresh = ruler.score("greedy", ToySide.chaser, fresh=True)
    freshSeeds = {job.seed for job in played.jobs} - ownSeeds
    assert freshSeeds and not freshSeeds & ownSeeds and list(fresh.members) == list(own.members)
    assert fresh.fresh and not own.fresh
    assert (tmp_path / "scores" / "toy" / "chaser-greedy.benchmark-toy-v1-fresh.json").exists()


def test_an_agent_is_measured_as_the_side_it_plays(tmp_path):
    agent = saveCheckpoint(tmp_path / "chaser.pt", ToySide.chaser)
    with pytest.raises(ValueError, match="plays chaser, not runner"):
        BenchmarkRuler(GAME, toyBenchmark(), 1).score(str(agent), ToySide.runner)


def test_a_score_lists_the_members_its_agent_trained_against(tmp_path):
    agent = tmp_path / "run" / "last.pt"
    meta = {"config": {"trainingOpponents": [{"spec": "random", "weight": 1.0}, {"spec": "tracker", "weight": 1.0}]}}
    saveCheckpointWithMeta(agent, meta)
    score = BenchmarkRuler(GAME, toyBenchmark(), 1).score(str(agent), ToySide.runner)
    assert score.trainedAgainst == ("random",) and "trained against random" in score.line()


def saveCheckpointWithMeta(path: Path, meta: dict) -> None:
    Checkpoint.new(GAME, ToySide.runner, NetworkSpec.of("mlp", hidden=8), meta).save(path)


def test_a_promotion_writes_the_next_version_with_its_additions_and_without_its_retirements(tmp_path):
    jack = saveCheckpoint(tmp_path / "runs" / "a" / "last.pt", ToySide.runner)  # a runner: the chasers' pool
    promoted = toyBenchmark().promoted(GAME, [str(jack)], ["random"])
    assert promoted.version == 2
    assert promoted.pools["chaser"] == (WeightedOpponent("greedy"), WeightedOpponent(portable(jack)))
    assert promoted.pools["runner"] == (WeightedOpponent("greedy"),)  # random retired from both
    path = promoted.write("Promoted from v1.")
    assert Benchmark.load(GAME, 2) == promoted and "Promoted from v1." in path.read_text()
    with pytest.raises(ValueError, match="never written twice"):
        promoted.write("again")


def test_a_promotion_adds_checkpoints_once_and_retires_members():
    with pytest.raises(ValueError, match="adds trained agents, checkpoints"):
        toyBenchmark().promoted(GAME, ["greedy"], [])
    with pytest.raises(ValueError, match="tracker is a member of no pool"):
        toyBenchmark().promoted(GAME, [], ["tracker"])


def test_a_symmetric_games_promotion_adds_to_its_one_pool(tmp_path):
    benchmark = Benchmark("tictactoe", 1, {"cross": (WeightedOpponent("random"),)})
    agent = tmp_path / "nought.pt"
    Checkpoint.new(TICTACTOE, TicTacToeSide.nought, NetworkSpec.of("mlp", hidden=8), {}).save(agent)
    promoted = benchmark.promoted(TICTACTOE, [str(agent)], [])
    assert [member.spec for member in promoted.pools["cross"]] == ["random", portable(agent)]
    with pytest.raises(ValueError, match="a member of cross's pool already"):
        promoted.promoted(TICTACTOE, [str(agent)], [])
