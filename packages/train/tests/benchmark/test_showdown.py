"""The showdown for a benchmark's challenger slots (train/benchmark/showdown.py),
on fixed scores: each pool's candidates (its challengers and the agents that
would join it) ranked by their score as agents of their own population, the
best holding the slots; a record appended to the log only when they change;
the anchors never change. And the benchmark command: measure, propose, promote."""

import pytest

from packages.train.tests.league.helpers import saveCheckpoint
from thoth.agents.paths import portable
from thoth.train import paths
from thoth.train.benchmark import __main__ as command
from thoth.train.benchmark.active_pool import ActivePool
from thoth.train.benchmark.benchmark import Benchmark
from thoth.train.benchmark.benchmark_log import BenchmarkLog
from thoth.train.benchmark.benchmark_ruler import BenchmarkRuler
from thoth.train.benchmark.showdown import Showdown
from thoth.train.testing.fixed_scores import fixedScore
from thoth.train.weighted_opponent import WeightedOpponent
from toychase.tictactoe_side import TicTacToeSide
from toychase.toy import GAME, TICTACTOE
from toychase.toy_side import ToySide

RUNNER, CHASER = ToySide.runner, ToySide.chaser
TOY = Benchmark(
    "toy", {"runner": (WeightedOpponent("greedy"),), "chaser": (WeightedOpponent("random"),)}, challengers=2, games=4
)


@pytest.fixture(autouse=True)
def benchmarksInTmp(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "STUDY_SETTINGS", tmp_path / "settings")
    monkeypatch.setattr(paths, "BENCHMARK_RECORDS", tmp_path / "records")


def agent(name: str) -> str:
    """An agent's checkpoint path, under the test's folder: its fixed scores go beside it."""
    return str(paths.BENCHMARK_RECORDS.parent / "agents" / f"{name}.pt")


def toyRuler() -> BenchmarkRuler:
    """The toy benchmark's ruler on its active pool as the log says now."""
    return BenchmarkRuler(GAME, ActivePool.of(TOY), 1)


def chasers(**rates: float) -> list[tuple[ToySide, str]]:
    """Chaser agents (candidates for the runners' pool) scored at their rates on the active pool."""
    ruler = toyRuler()
    return [(CHASER, fixedScore(ruler, agent(name), CHASER, rate)) for name, rate in rates.items()]


def promoted(agents, source: str | None = None) -> int | None:
    showdown = Showdown(toyRuler())
    return showdown.promote(showdown.pools(agents), source)


def test_the_best_candidates_hold_the_slots_and_the_record_says_who_and_from_where():
    assert promoted(chasers(weak=0.3, best=0.8, good=0.6), source="league-1") == 1
    (record,) = BenchmarkLog("toy").promotions()
    assert [(c.agent, c.side, c.score) for c in record.challengers["runner"]] == [
        (agent("best"), "chaser", 0.8),
        (agent("good"), "chaser", 0.6),
    ]
    assert record.challengers["chaser"] == () and record.replaced == {"runner": (), "chaser": ()}
    assert record.source == "league-1"
    pool = ActivePool.of(TOY)
    assert [member.spec for member in pool.members(GAME, RUNNER)] == ["greedy", agent("best"), agent("good")]


def test_a_record_is_appended_only_when_the_slots_change():
    promoted(chasers(best=0.8, good=0.6))
    assert promoted(chasers(weaker=0.5)) is None  # the challengers, measured on their pool again, stay ahead
    assert len(BenchmarkLog("toy").promotions()) == 1


def test_a_stronger_candidate_replaces_the_weakest_challenger_and_the_anchors_stay():
    promoted(chasers(best=0.8, good=0.6))
    fixedScore(toyRuler(), agent("best"), CHASER, 0.7)  # the challengers' scores on the pool they are in now
    fixedScore(toyRuler(), agent("good"), CHASER, 0.5)
    assert promoted(chasers(strong=0.75)) == 2
    latest = BenchmarkLog("toy").promotions()[-1]
    assert [c.agent for c in latest.challengers["runner"]] == [agent("strong"), agent("best")]
    assert latest.replaced["runner"] == (agent("good"),)
    assert ActivePool.of(TOY).members(GAME, RUNNER)[0] == WeightedOpponent("greedy")


def test_an_agent_joins_the_pool_of_the_population_it_plays_against():
    ruler = toyRuler()
    runner = fixedScore(ruler, agent("runner"), RUNNER, 0.6)  # ranked as a runner, a member of the chasers' pool
    (runners, chasersPool) = Showdown(ruler).pools([(RUNNER, runner)])
    assert runners.ranked == () and [c.agent for c in chasersPool.ranked] == [runner]


def test_a_symmetric_games_agent_joins_its_own_pool():
    benchmark = Benchmark("tictactoe", {"cross": (WeightedOpponent("random"),)}, challengers=1)
    ruler = BenchmarkRuler(TICTACTOE, ActivePool.of(benchmark), 1)
    player = fixedScore(ruler, agent("player"), TicTacToeSide.nought, 0.7)
    showdown = Showdown(ruler)
    assert showdown.promote(showdown.pools([(TicTacToeSide.nought, player)]), None) == 1
    members = ActivePool.of(benchmark).members(TICTACTOE, TicTacToeSide.cross)
    assert [member.spec for member in members] == ["random", player]


def test_an_anchor_is_no_candidate():
    with pytest.raises(ValueError, match="greedy: an anchor of runner's pool"):
        Showdown(toyRuler()).pools([(CHASER, "greedy")])


def writeToyConfig() -> None:
    path = Benchmark.path("toy")
    path.parent.mkdir(parents=True)
    path.write_text('challengers = 1\ngames = 4\n[anchors]\nrunner = ["greedy"]\nchaser = ["random"]\n')


def test_the_command_measures_an_agent_with_both_means(capsys):
    writeToyConfig()
    command.main(["--game", "toy", "random", "--side", "runner", "--workers", "1"])
    out = capsys.readouterr().out
    assert out.startswith("random as runner: pool ") and ", anchors " in out and "pool of log record 0" in out
    with pytest.raises(SystemExit, match="random is a bot of runner and chaser: say which with --side"):
        command.main(["--game", "toy", "random"])


def test_propose_writes_nothing_and_promote_appends_its_record(tmp_path, capsys):
    writeToyConfig()
    chaser = str(saveCheckpoint(tmp_path / "league" / "deploy" / "chaser.pt", CHASER))
    command.main(["--game", "toy", "propose", chaser, "--workers", "1"])
    proposal = capsys.readouterr().out
    assert f"runner's pool, 1 challenger slots: {portable(chaser)} in; no one out" in proposal
    assert BenchmarkLog("toy").promotions() == []
    command.main(["--game", "toy", "promote", chaser, "--source", "league", "--workers", "1"])
    out = capsys.readouterr().out.splitlines()
    assert out[-1] == f"appended record 1 to {BenchmarkLog('toy').path}"
    command.main(["--game", "toy", "promote", chaser, "--workers", "1"])
    assert capsys.readouterr().out.splitlines()[-1] == "the slots are unchanged: nothing appended"
    with pytest.raises(SystemExit, match="promote needs candidates"):
        command.main(["--game", "toy", "promote"])
