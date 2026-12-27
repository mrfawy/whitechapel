"""Who joins a benchmark's members (train/benchmark/promoter.py), on fixed
scores: a candidate that beats its rival's mix joins its population in a
new version, plays every rival member, and the version's mixes are solved;
one that doesn't stays out; the members never leave. And the benchmark
command: measure, propose, promote, ratings."""

import pytest

from packages.train.tests.benchmark.toy_benchmark import TOY, anchorsPlayed, toyRuler
from packages.train.tests.league.helpers import saveCheckpoint
from thoth.agents.paths import portable
from thoth.train.benchmark import __main__ as command
from thoth.train.benchmark.benchmark import Benchmark
from thoth.train.benchmark.benchmark_store import BenchmarkStore
from thoth.train.benchmark.contestant import Contestant
from thoth.train.benchmark.promoter import Promoter
from thoth.train.testing.fixed_scores import fixedScore
from toychase.toy_side import ToySide

RUNNER, CHASER = ToySide.runner, ToySide.chaser


def runner(store, tmp_path, name: str, rate: float) -> tuple[ToySide, str]:
    """A runner network scored at `rate` against the chasers' mix (whose bar is one half)."""
    agent = str(saveCheckpoint(tmp_path / f"{name}.pt", RUNNER))
    return RUNNER, fixedScore(toyRuler(store), agent, RUNNER, rate)


def test_a_candidate_that_beats_the_mix_joins_in_a_new_version_and_plays_every_rival_member(store, tmp_path):
    strong = runner(store, tmp_path, "strong", 0.8)
    promoter = Promoter(toyRuler(store))
    assert promoter.promote(promoter.candidates([strong]), "a-league") == 1
    version, joined = store.latest(), portable(strong[1])
    assert [(e.agent, e.score.value if e.score else None) for e in version.added["runner"]] == [(joined, 0.8)]
    assert version.source == "a-league" and version.added["chaser"] == ()
    assert list(version.mixes["runner"]) == ["greedy", "random", joined]
    assert sum(version.mixes["runner"].values()) == pytest.approx(1)
    assert store.members()["runner"] == ("greedy", "random", joined)
    table, member = store.table(), Contestant("runner", joined)
    assert all(table.record(member, Contestant("chaser", chaser)).games >= TOY.games for chaser in ("random", "greedy"))


def test_a_candidate_that_doesnt_beat_the_mix_stays_out_and_no_version_is_made(store, tmp_path):
    level = runner(store, tmp_path, "level", 0.52)  # above the bar, within its noise
    promoter = Promoter(toyRuler(store))
    assert promoter.promote(promoter.candidates([level]), None) is None
    assert len(store.versions()) == 1 and store.members()["runner"] == TOY.anchors["runner"]


def test_of_several_candidates_only_those_that_beat_the_mix_join(store, tmp_path):
    candidates = [runner(store, tmp_path, "strong", 0.8), runner(store, tmp_path, "weak", 0.3)]
    promoter = Promoter(toyRuler(store))
    promoter.promote(promoter.candidates(candidates), None)
    assert store.members()["runner"] == ("greedy", "random", portable(candidates[0][1]))


def test_a_member_is_no_candidate(store):
    with pytest.raises(ValueError, match="greedy is a member of runner's population already"):
        Promoter(toyRuler(store)).candidates([(RUNNER, "greedy")])


def writeToyConfig() -> None:
    """The toy benchmark's config, and its anchors' matches in its store."""
    path = Benchmark.path("toy")
    path.parent.mkdir(parents=True)
    path.write_text('games = 4\nseed = 3\n[anchors]\nrunner = ["greedy", "random"]\nchaser = ["random", "greedy"]\n')
    with BenchmarkStore(TOY) as store:
        anchorsPlayed(store)


def test_the_command_measures_an_agent_against_the_mix(capsys):
    writeToyConfig()
    command.main(["--game", "toy", "random", "--side", "runner", "--workers", "1"])
    out = capsys.readouterr().out
    assert out.startswith("random as runner: mix ") and ", bar 50.0%: " in out and "; version 0)" in out
    with pytest.raises(SystemExit, match="random is a bot of runner and chaser: say which with --side"):
        command.main(["--game", "toy", "random"])


def test_propose_adds_no_member_and_promote_makes_a_version(tmp_path, capsys):
    writeToyConfig()
    chaser = str(saveCheckpoint(tmp_path / "league" / "deploy" / "chaser.pt", CHASER))
    with BenchmarkStore(TOY) as store:
        fixedScore(toyRuler(store), chaser, CHASER, 0.9)
    command.main(["--game", "toy", "propose", chaser, "--workers", "1"])
    assert capsys.readouterr().out.startswith(f"joins: {portable(chaser)} as chaser: mix 90.0%")
    with BenchmarkStore(TOY) as store:
        assert len(store.versions()) == 1
    command.main(["--game", "toy", "promote", chaser, "--source", "league", "--workers", "1"])
    assert capsys.readouterr().out.splitlines()[-1] == f"version 1, in {BenchmarkStore.path('toy')}"
    with pytest.raises(SystemExit, match=f"{portable(chaser)} is a member of chaser's population already"):
        command.main(["--game", "toy", "promote", chaser, "--workers", "1"])
    with pytest.raises(SystemExit, match="promote needs candidates"):
        command.main(["--game", "toy", "promote"])


def test_ratings_print_every_agent_of_the_table_best_first_and_play_nothing(capsys):
    writeToyConfig()
    command.main(["--game", "toy", "ratings"])
    lines = capsys.readouterr().out.splitlines()
    ratings = [float(line.split("±")[0]) for line in lines]
    assert len(lines) == 4 and ratings == sorted(ratings, reverse=True)
    assert {line.split()[-1] for line in lines[:2]} == {"greedy"}  # each side's greedy above both randoms
    assert next(line for line in lines if line.endswith("runner greedy")).split() == ["0", "±", "0", "runner", "greedy"]
    with BenchmarkStore(TOY) as store:
        assert not store.latest().solved  # nothing played, nothing solved
