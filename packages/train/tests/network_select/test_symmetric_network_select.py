"""A network selection (train/network_select/) on Connect Four, a symmetric
game: one population plays both seats, so the payoff matrix is its candidates
against themselves, each pair played from both seats, with one Nash mix."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from packages.train.tests.network_select.selection_fakes import (
    FakeImitator,
    FakeTrainer,
    candidateId,
    makePolicy,
    trainedIn,
    trainedRounds,
)
from whitechapel.toy.connect_four.connect_four_seat import ConnectFourSeat
from whitechapel.toy.toy import CONNECT_FOUR, CONNECT_FOUR_OPTION, PLAYERS
from whitechapel.train.network_select.__main__ import configOf, parseArgs
from whitechapel.train.network_select.candidate_grid import candidateGrid
from whitechapel.train.network_select.network_select import NetworkSelect
from whitechapel.train.network_select.network_select_config import NetworkSelectConfig
from whitechapel.train.network_select.round_record import RoundRecord
from whitechapel.train.network_select.selection_workers import SelectionWorkers
from whitechapel.train.population_roles import PopulationRoles
from whitechapel.train.tally import Tally

FIRST_MOVE = 0.6  # the first seat's win rate between equals
STRONG = {"player-2": 0.2}  # what a candidate adds to its rate against an equal


class FakeDuels:
    """The first seat wins FIRST_MOVE of the games between equals; player 2 is
    STRONG points better, and a trained candidate gains `gain` a round it
    trained. After `stopAfter` matches, the machine goes down."""

    def __init__(self, gain=0.0, stopAfter: int | None = None):
        self.jobs, self.gain, self.stopAfter, self.played = [], gain, stopAfter, 0

    def __call__(self, game, jobs, workers):
        self.jobs.append(list(jobs))
        for job in jobs:
            if self.stopAfter is not None and self.played >= self.stopAfter:
                raise RuntimeError("the machine went down")
            self.played += 1
            rate = FIRST_MOVE + strength(job.firstSpec, self.gain) - strength(job.secondSpec, self.gain)
            wins = round(rate * job.games)
            yield job, Tally(job.games, {"red": wins, "yellow": job.games - wins})


def strength(spec: str, gain: float) -> float:
    return STRONG.get(candidateId(spec), 0.0) + gain * trainedRounds(spec)


def config(**overrides) -> NetworkSelectConfig:
    small = {"net": ["gnn"], "hidden": [8], "headWidth": [0], "headLayers": [None]}
    actor = {"layers": [1, 2, 3], **small}
    settings = {
        "name": "c4",
        "populations": (PLAYERS,),
        "candidates": candidateGrid(PLAYERS, actor, {field: [None] for field in actor}),
        "games": 20,
        "maxRounds": 2,
        "parallel": 1,
        # the candidates copy the greedy bot, from its games against the one population's pool
        "roles": {PLAYERS.name: PopulationRoles(teacher="greedy", pool=("greedy", "random"))},
    }
    return NetworkSelectConfig(**{**settings, **overrides})


def selection(tmp_path, trainer=None, matches=None, **overrides):
    fakes = SimpleNamespace(imitator=FakeImitator(), trainer=trainer or FakeTrainer(), matches=matches or FakeDuels())
    workers = SelectionWorkers(fakes.imitator, fakes.trainer, fakes.matches, makePolicy)
    run = NetworkSelect(config(**overrides), CONNECT_FOUR, workers, root=tmp_path)
    return run, fakes


def roundOf(run, number) -> RoundRecord:
    return RoundRecord.load(run.roundPath(number), (PLAYERS,))


def seatedIds(job) -> tuple[str, str]:
    return candidateId(job.firstSpec), candidateId(job.secondSpec)


def test_the_matrix_is_square_with_a_half_against_itself(tmp_path):
    run, _ = selection(tmp_path, maxRounds=0)
    run.run()
    first = roundOf(run, 0)
    wins = np.array(first.matrix)
    assert wins.shape == (3, 3) and list(np.diag(wins)) == [0.5, 0.5, 0.5]
    assert wins + wins.T == pytest.approx(np.ones((3, 3)))  # a cell below the diagonal is the rest of its mirror
    # the first move's advantage cancels: player 2 wins 70% against either other, they 50% between them
    assert wins[1] == pytest.approx([0.7, 0.5, 0.7]) and wins[0] == pytest.approx([0.5, 0.3, 0.5])


def test_each_pair_is_played_once_from_both_seats_on_the_same_seeds(tmp_path):
    run, fakes = selection(tmp_path, maxRounds=0)
    run.run()
    [jobs] = fakes.matches.jobs
    pairs = [seatedIds(job) for job in jobs]
    assert sorted(pairs) == [  # each pair each way round, and nobody against itself
        ("player-1", "player-2"),
        ("player-1", "player-3"),
        ("player-2", "player-1"),
        ("player-2", "player-3"),
        ("player-3", "player-1"),
        ("player-3", "player-2"),
    ]
    assert {(job.games, job.seed) for job in jobs} == {(10, run.config.matrixSeed)}  # the pair's 20, split


def test_an_odd_number_of_games_gives_the_first_seating_the_odd_one(tmp_path):
    run, fakes = selection(tmp_path, maxRounds=0, games=21)
    run.run()
    games = {seatedIds(job): job.games for job in fakes.matches.jobs[0]}
    assert games[("player-1", "player-2")] == 11 and games[("player-2", "player-1")] == 10


def test_it_has_one_nash_mix_and_strengths_against_it(tmp_path):
    run, _ = selection(tmp_path, maxRounds=0)
    run.run()
    first = roundOf(run, 0)
    assert set(first.mixes) == {PLAYERS.name} and list(first.nash(PLAYERS)) == pytest.approx([0.0, 1.0, 0.0])
    assert first.value == pytest.approx(0.5)  # the mix against itself
    rates, margins = first.strengths()[PLAYERS.name]
    assert list(rates) == pytest.approx([0.3, 0.5, 0.3])
    assert margins[1] == 0.0  # player 2 against itself: one half, without a game


def test_every_candidate_trains_against_its_own_populations_mix_from_both_seats(tmp_path):
    run, fakes = selection(tmp_path, maxRounds=1, budget=1_000)
    run.run()
    first = roundOf(run, 0)
    assert sorted(trainedIn(r, 1) for r in fakes.trainer.calls) == ["player-1", "player-2", "player-3"]
    for request in fakes.trainer.calls:
        assert request.config.population == PLAYERS
        assert request.opponents.weights == pytest.approx(list(first.opponentMix(PLAYERS, 0.2)))
        assert set(request.opponents.members) == {ConnectFourSeat.red, ConnectFourSeat.yellow}


def test_a_candidate_clearly_behind_is_dropped_from_both_seats(tmp_path):
    run, fakes = selection(tmp_path, maxRounds=2, games=200, finalists=2)
    run.run()
    zero, one = roundOf(run, 0), roundOf(run, 1)
    assert zero.behind(PLAYERS) == one.behind(PLAYERS) == {"player-1", "player-3"}
    assert one.dropped == {"player-1": 1}  # the weaker by name of two equals; two stay
    assert all("player-1" not in seatedIds(job) for job in fakes.matches.jobs[2])
    assert roundOf(run, 2).nash(PLAYERS)[0] == 0.0


def test_a_round_whose_matches_stopped_plays_only_the_seatings_left(tmp_path):
    broken, _ = selection(tmp_path, matches=FakeDuels(stopAfter=3), maxRounds=0)
    with pytest.raises(RuntimeError):
        broken.run()
    assert len(json.loads(broken.gamesPath(0).read_text())) == 3
    resumed, fakes = selection(tmp_path, maxRounds=0)
    resumed.run()
    whole, _ = selection(tmp_path / "whole", maxRounds=0)
    whole.run()
    assert len(fakes.matches.jobs[0]) == 3 and roundOf(resumed, 0).matrix == roundOf(whole, 0).matrix


def test_the_report_has_one_table(tmp_path):
    run, _ = selection(tmp_path, maxRounds=1, budget=1_000)
    run.run()
    report = run.writeReport()
    assert report.count("candidates, strongest") == 1 and "player candidates" in report
    assert "player: level with the best (player-2)" in report


def test_a_config_file_is_a_selection(tmp_path):
    file = tmp_path / "network_select.toml"
    file.write_text(
        f'game = "{CONNECT_FOUR_OPTION[1]}"\nname = "c4"\n'
        '[player.actor]\nnet = "gnn"\nlayers = [1, 2]\nhidden = 8\nhead-width = 0\n'
        '[player]\nteacher = "greedy"\npool = ["greedy", "random"]\n'
    )
    loaded = configOf(CONNECT_FOUR, parseArgs(CONNECT_FOUR, [*CONNECT_FOUR_OPTION, "--config", str(file)]))
    assert loaded.populations == (PLAYERS,)
    assert [c.id for c in loaded.of(PLAYERS)] == ["player-1", "player-2"]
    assert loaded.roles["player"] == PopulationRoles(teacher="greedy", pool=("greedy", "random"))
