"""A league's matches traced (train/league/match_traces.py, the Matchmaker's
traced jobs): each generation's matches in one trace, matches-<generation>,
written after every match and continued when a generation resumes."""

from itertools import product

from packages.train.tests.league.helpers import GAME, newLeague
from whitechapel.core.testing.present import present
from whitechapel.telemetry.replay import replay
from whitechapel.telemetry.trace_files import gamesFile, readTrace
from whitechapel.train.league.match_traces import MatchTraces
from whitechapel.train.league.matchmaker import Matchmaker
from whitechapel.train.matches import matches
from whitechapel.train.matches.match_job import MatchJob


def played(seed: int):
    """A traced match of the toy's bots, two games."""
    return present(matches.playJob(GAME, MatchJob("greedy", "random", 2, seed, traced=True)).trace)


def test_a_generations_matches_go_into_its_trace_and_a_resumed_one_continues_it(tmp_path):
    traces = MatchTraces(tmp_path / "traces", GAME)
    traces.add(1, played(7))
    traces.add(1, played(9))
    assert [game.seed for game in readTrace(tmp_path / "traces" / "matches-1").games] == [7, 8, 9, 10]
    MatchTraces(tmp_path / "traces", GAME).add(1, played(11))  # a generation resumed after a crash
    traces.add(2, played(13))
    resumed = readTrace(tmp_path / "traces" / "matches-1")
    assert [game.seed for game in resumed.games] == [7, 8, 9, 10, 11, 12] and resumed.name == "matches-1"
    assert [game.game for game in resumed.games] == list(range(6))
    assert [game.seed for game in readTrace(tmp_path / "traces" / "matches-2").games] == [13, 14]


def test_the_bootstraps_matches_are_traced_as_generation_0_and_replay(tmp_path):
    lg = newLeague(tmp_path)
    lg.population.addPools()
    Matchmaker(lg.config, lg.registry, GAME, matches.playJobs).playMissing()
    trace = readTrace(lg.config.tracesFolder / "matches-0")
    assert len(trace.games) == len(_pairs(lg)) * lg.config.evalGames  # every runner of the pools against every chaser
    pairs = {(game.players["runner"], game.players["chaser"]) for game in trace.games}
    assert {(runner.spec, chaser.spec) for runner, chaser in _pairs(lg)} == pairs
    assert all(len(list(replay(GAME, trace, row))) == len(trace.decisionsOf(row)) for row in trace.games[:4])


def test_with_the_leagues_telemetry_off_its_matches_leave_no_trace(tmp_path):
    lg = newLeague(tmp_path, telemetry=False)
    lg.population.addPools()
    Matchmaker(lg.config, lg.registry, GAME, matches.playJobs).playMissing()
    assert not gamesFile(lg.config.tracesFolder / "matches-0").exists()


def _pairs(lg):
    return list(product(lg.registry.population.players(GAME.sides[0]), lg.registry.population.players(GAME.sides[1])))
