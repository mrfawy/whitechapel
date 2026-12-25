"""Evaluation matches (matches.py) and the checkpoint paths the league records."""

from dataclasses import replace

import pytest

from whitechapel.agents import paths as agentsPaths
from whitechapel.agents.checkpoint import Checkpoint
from whitechapel.agents.networks import NetworkSpec
from whitechapel.agents.paths import ROOT, portable
from whitechapel.core.metrics import WIN
from whitechapel.core.policy_registry import POLICIES
from whitechapel.core.testing.present import present
from whitechapel.telemetry.replay import replay
from whitechapel.toy.toy import GAME
from whitechapel.toy.toy_game import CATCH
from whitechapel.toy.toy_side import ToySide
from whitechapel.train.league import match_seeds
from whitechapel.train.matches import matches
from whitechapel.train.matches.match_job import MatchJob


def test_matches_are_reproducible():
    runner, chaser = POLICIES.make(ToySide.runner, "greedy"), POLICIES.make(ToySide.chaser, "random")
    a = matches.play(GAME, runner, chaser, games=3, seed=7)
    b = matches.play(GAME, runner, chaser, games=3, seed=7)
    assert a == b and a.games == 3 and 0 <= a.winsOf(ToySide.runner) <= 3
    assert a.winsOf(ToySide.runner) + a.winsOf(ToySide.chaser) == 3 and a.hits.get(CATCH, 0) <= a.winsOf(ToySide.chaser)
    assert a.rate(WIN, ToySide.runner) == a.winsOf(ToySide.runner) / 3


def test_checkpoint_paths_inside_the_root_are_recorded_relative(tmp_path):
    inside = ROOT / "training" / "checkpoints" / "run" / "best.pt"
    assert portable(inside) == "training/checkpoints/run/best.pt"
    assert portable(tmp_path / "x.pt") == str(tmp_path / "x.pt")  # outside the root: unchanged


def test_a_pairing_always_gets_the_same_seed():
    # the formula decides which games every pair of league players has played: never change it
    assert match_seeds.matchSeed(1, 2) == 101_002 and match_seeds.matchSeed(7, 31) == 107_031


def test_a_match_is_the_games_first_side_against_its_second():
    chaser, runner = POLICIES.make(ToySide.chaser, "random"), POLICIES.make(ToySide.runner, "random")
    with pytest.raises(ValueError, match="a match is runner against chaser"):
        matches.play(GAME, chaser, runner, games=1, seed=1)


def test_matches_in_worker_processes_give_the_same_results_as_one_by_one():
    jobs = [
        MatchJob("greedy", "random", games=2, seed=7),
        MatchJob("greedy", "tracker", games=2, seed=9),
        MatchJob("random", "random", games=1, seed=11),
    ]
    oneByOne = dict(matches.playJobs(GAME, jobs, workers=1))
    parallel = dict(matches.playJobs(GAME, jobs, workers=3))
    assert parallel == oneByOne and set(parallel) == set(jobs)
    runner, chaser = POLICIES.make(ToySide.runner, "greedy"), POLICIES.make(ToySide.chaser, "random")
    expected = matches.play(GAME, runner, chaser, 2, 7)
    assert oneByOne[jobs[0]].tally == expected and oneByOne[jobs[0]].trace is None  # not traced


def test_a_traced_match_plays_the_same_games_and_returns_them_as_a_trace_that_replays(tmp_path, monkeypatch):
    monkeypatch.setattr(agentsPaths, "ROOT", tmp_path)
    network = tmp_path / "training" / "chaser.pt"
    Checkpoint.new(GAME, ToySide.chaser, NetworkSpec.of("mlp", hidden=8), {}).save(network)
    job = MatchJob("greedy", str(network), games=3, seed=7)
    untraced = matches.playJob(GAME, job)
    traced = matches.playJob(GAME, replace(job, traced=True))
    trace = present(traced.trace)
    assert traced.tally == untraced.tally and len(trace.games) == 3
    assert [game.seed for game in trace.games] == [7, 8, 9]
    # the players as the job names them, a checkpoint relative to the root (so the trace replays on another machine)
    assert all(game.players == {"runner": "greedy", "chaser": "training/chaser.pt"} for game in trace.games)
    assert sum(game.winner == "runner" for game in trace.games) == traced.tally.winsOf(ToySide.runner)
    for row in trace.games:
        assert len(list(replay(GAME, trace, row))) == len(trace.decisionsOf(row))  # the same game, to its winner


def test_a_probe_has_its_own_seeds():
    assert match_seeds.probeSeed(3, 12) == 50_030_012 != match_seeds.matchSeed(3, 12)


def test_a_network_plays_a_game_the_same_whether_it_is_a_matchs_first_or_a_later_one(tmp_path):
    # its sampling is seeded by each game's own stream: what it drew in the games before changes nothing
    network = tmp_path / "chaser.pt"
    Checkpoint.new(GAME, ToySide.chaser, NetworkSpec.of("mlp", hidden=8), {}).save(network)
    later = present(matches.playJob(GAME, MatchJob("random", str(network), games=3, seed=7, traced=True)).trace)
    first = present(matches.playJob(GAME, MatchJob("random", str(network), games=1, seed=9, traced=True)).trace)
    [third] = [row for row in later.games if row.seed == 9]
    [alone] = first.games
    assert (third.winner, [(d.side, d.action) for d in later.decisionsOf(third)]) == (
        alone.winner,
        [(d.side, d.action) for d in first.decisionsOf(alone)],
    )
