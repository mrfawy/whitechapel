"""The benchmark (train/benchmark/): its config per game, its store (its
versions, every game it plays, its measurements), each version's mix of
its members, and an agent measured against its rival's mix as a run's
evaluation plays, once per version."""

from pathlib import Path

import pytest

from packages.train.tests.benchmark.toy_benchmark import TOY, RecordedMatches, anchorsPlayed, toyRuler
from packages.train.tests.league.helpers import saveCheckpoint
from thoth.agents.checkpoint import Checkpoint
from thoth.agents.networks import NetworkSpec
from thoth.agents.paths import portable
from thoth.train import paths
from thoth.train.benchmark.active_mix import ActiveMix
from thoth.train.benchmark.benchmark import Benchmark
from thoth.train.benchmark.benchmark_ruler import BenchmarkRuler
from thoth.train.benchmark.benchmark_store import BenchmarkStore
from thoth.train.benchmark.contestant import Contestant
from thoth.train.benchmark.entrant import Entrant
from thoth.train.estimate import Estimate
from thoth.train.win_record import WinRecord
from toychase.tictactoe_side import TicTacToeSide
from toychase.toy import GAME, TICTACTOE
from toychase.toy_side import ToySide

RUNNER, CHASER = ToySide.runner, ToySide.chaser
TRACKER = Contestant("chaser", "tracker")


def writeConfig(game: str, text: str) -> Path:
    path = Benchmark.path(game)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def test_a_benchmark_config_holds_each_populations_anchors_its_games_seed_and_episode():
    anchors = '[anchors]\nrunner = ["greedy", "random"]\nchaser = ["random", "greedy"]\n'
    writeConfig("toy", 'games = 4\nseed = 3\nepisode = "short"\n' + anchors)
    assert Benchmark.load(GAME) == Benchmark("toy", TOY.anchors, games=4, seed=3, episode="short")
    assert Benchmark.load(GAME).episodeOf(GAME) == "short" and TOY.episodeOf(GAME) == "full"


def test_a_benchmark_config_with_a_mistake_is_refused():
    writeConfig("toy", '[anchors]\nrunner = ["greedy"]\nchaser = ["random"]\nbudget = 3\n')
    with pytest.raises(ValueError, match="no such key: anchors-budget"):
        Benchmark.load(GAME)
    writeConfig("toy", '[anchors]\nrunner = ["greedy"]\n')
    with pytest.raises(ValueError, match="chaser's population has anchors"):
        Benchmark.load(GAME)
    writeConfig("toy", 'episode = "night"\n[anchors]\nrunner = ["greedy"]\nchaser = ["random"]\n')
    with pytest.raises(ValueError, match="toy has no episode 'night'"):
        Benchmark.load(GAME)


def test_a_new_store_holds_version_0_its_anchors_and_no_mix_yet(store):
    (version,) = store.versions()
    assert version.number == 0 and version.agentsOf("runner") == ("greedy", "random") and not version.solved
    assert store.members() == {"runner": ("greedy", "random"), "chaser": ("random", "greedy")}
    assert BenchmarkStore.path("toy") == paths.BENCHMARK_RECORDS / "toy" / "benchmark.sqlite"


def test_the_store_keeps_every_match_and_the_table_reads_a_pair_from_either_side(store):
    a, b = Contestant("runner", "greedy"), Contestant("chaser", "random")
    store.addMatches(a, [(b, WinRecord(3, 4))])
    store.addMatches(b, [(a, WinRecord(1, 4))])
    store.close()
    with BenchmarkStore(TOY) as reopened:
        table = reopened.table()
        assert table.record(a, b) == WinRecord(6, 8) and table.record(b, a) == WinRecord(2, 8)
        assert table.contestants() == [a, b] and len(reopened.versions()) == 1


def test_a_new_benchmark_plays_each_pair_of_its_anchors_one_match_then_solves_its_mix_once(store):
    played = RecordedMatches()
    ruler = BenchmarkRuler(GAME, store, 1, played)
    ruler.completeVersion()
    table = store.table()
    for runner in ("greedy", "random"):
        for chaser in ("random", "greedy"):
            assert table.record(Contestant("runner", runner), Contestant("chaser", chaser)).games == 4
    before = len(played.jobs)
    assert before > 0 and ruler.mix.solved and store.latest().solved
    ruler.completeVersion()
    assert len(played.jobs) == before  # solved already: nothing played again


def test_each_populations_mix_weighs_its_stronger_member_more_and_the_bar_is_its_bests_score(store):
    mix = toyRuler(store).mix
    runners, chasers = mix.weights(RUNNER), mix.weights(CHASER)
    assert runners["greedy"] > runners["random"] > 0 and chasers["greedy"] > chasers["random"] > 0
    # the greedy runner, the best: it beats the random chaser always and is even with the greedy one
    assert mix.bar(RUNNER) == pytest.approx(chasers["random"] * 1.0 + chasers["greedy"] * 0.5, abs=1e-3)


def test_a_versions_mix_stays_fixed_as_games_are_added(store):
    ruler = toyRuler(store)
    solved = ruler.mix.weights(CHASER)
    store.addMatches(Contestant("runner", "random"), [(Contestant("chaser", "greedy"), WinRecord(400, 400))])
    assert ruler.mix.weights(CHASER) == solved


def test_an_unsolved_mix_measures_nothing(store):
    with pytest.raises(ValueError, match="version 0's mix is not solved yet"):
        ActiveMix.of(GAME, store).weights(RUNNER)


def test_an_agent_plays_its_rivals_members_of_weight_and_its_games_join_the_table(store):
    played = RecordedMatches()
    score = toyRuler(store, played).score("random", RUNNER)
    assert score.weights.keys() == {"random", "greedy"} and score.version == 0  # the chasers' mix: both, by rating
    assert sum(record.games for record in score.members.values()) == 4
    assert {(job.firstSpec, job.secondSpec) for job in played.jobs} == {("random", "random"), ("random", "greedy")}
    greedy = score.members["greedy"].games
    assert store.table().record(Contestant("runner", "random"), Contestant("chaser", "greedy")).games == 4 + greedy


def test_a_symmetric_games_agent_plays_its_own_populations_mix_from_both_seats(tmp_path):
    network = str(tmp_path / "player.pt")
    Checkpoint.new(TICTACTOE, TicTacToeSide.cross, NetworkSpec.of("mlp", hidden=8), {}).save(Path(network))
    benchmark = Benchmark("tictactoe", {"cross": ("random", portable(network))}, games=6)
    with BenchmarkStore(benchmark) as store:
        member = Contestant("cross", portable(network))
        store.addMatches(Contestant("cross", "random"), [(member, WinRecord(5, 6))])
        ruler = BenchmarkRuler(TICTACTOE, store, 1)
        ruler.completeVersion()
        weights = ruler.mix.weights(TicTacToeSide.cross)  # random, the stronger: the larger share
        assert weights["random"] > weights[portable(network)] > 0
        # random, the best (its worst match 5/6), even against itself
        bar = weights["random"] * 0.5 + weights[portable(network)] * 5 / 6
        assert ruler.mix.bar(TicTacToeSide.nought) == pytest.approx(bar, abs=1e-3)
        played = RecordedMatches()
        score = BenchmarkRuler(TICTACTOE, store, 1, played).score(network, TicTacToeSide.nought)
    assert sum(record.games for record in score.members.values()) == 6
    assert {(network, "random"), ("random", network)} <= {(job.firstSpec, job.secondSpec) for job in played.jobs}


def test_an_agent_is_measured_once_per_version_and_kept_in_the_store(store, tmp_path):
    agent = str(saveCheckpoint(tmp_path / "run" / "last.pt", RUNNER))
    played = RecordedMatches()
    ruler = toyRuler(store, played)
    first = ruler.score(agent, RUNNER)
    measuredJobs = len(played.jobs)
    assert ruler.score(agent, RUNNER) == first and len(played.jobs) == measuredJobs
    assert first.agent == portable(agent) and toyRuler(store).cached(agent, RUNNER) == first  # another ruler finds it


def test_a_promotion_makes_a_version_whose_members_play_every_rival_member(store):
    ruler = toyRuler(store)
    assert store.promote("a-league", {"runner": (), "chaser": (Entrant("tracker", Estimate(0.9, 0.001)),)}) == 1
    ruler.completeVersion()
    version = store.latest()
    assert version.number == 1 and version.source == "a-league" and version.solved
    assert version.added["chaser"] == (Entrant("tracker", Estimate(0.9, 0.001)),)
    assert store.members()["chaser"] == ("random", "greedy", "tracker") and ruler.mix.version == 1
    assert [store.table().record(TRACKER, Contestant("runner", r)).games for r in ("greedy", "random")] == [4, 4]


def test_a_new_version_measures_an_agent_again(store, tmp_path):
    agent = str(saveCheckpoint(tmp_path / "run" / "last.pt", RUNNER))
    ruler = toyRuler(store)
    ruler.score(agent, RUNNER)
    store.promote(None, {"chaser": (Entrant("tracker"),)})
    for runner in ("greedy", "random"):  # no runner escapes the tracker
        store.addMatches(Contestant("runner", runner), [(TRACKER, WinRecord(0, 4))])
    ruler.completeVersion()
    chasers = ruler.mix.weights(CHASER)
    assert max(chasers, key=chasers.__getitem__) == "tracker"  # the strongest chaser: the largest share
    assert ruler.cached(agent, RUNNER) is None
    score = ruler.score(agent, RUNNER)
    assert "tracker" in score.members and score.version == 1 and ruler.cached(agent, RUNNER) == score


def test_an_agent_is_measured_as_the_side_it_plays(store, tmp_path):
    agent = saveCheckpoint(tmp_path / "chaser.pt", CHASER)
    with pytest.raises(ValueError, match="plays chaser, not runner"):
        toyRuler(store).score(str(agent), RUNNER)


def test_a_score_lists_the_members_its_agent_trained_against(store, tmp_path):
    agent = tmp_path / "run" / "last.pt"
    meta = {"config": {"trainingOpponents": [{"spec": "greedy", "weight": 1.0}, {"spec": "tracker", "weight": 1.0}]}}
    Checkpoint.new(GAME, RUNNER, NetworkSpec.of("mlp", hidden=8), meta).save(agent)
    score = toyRuler(store).score(str(agent), RUNNER)
    assert score.trainedAgainst == ("greedy",) and "trained against greedy" in score.line()


def test_the_mix_needs_every_pair_of_rival_members_in_the_table(store):
    mix = ActiveMix.of(GAME, store)
    assert (Contestant("runner", "greedy"), Contestant("chaser", "random")) in mix.missingPairs()
    anchorsPlayed(store)
    assert ActiveMix.of(GAME, store).missingPairs() == []
