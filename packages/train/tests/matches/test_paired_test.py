"""The paired test (train/matches/paired_test.py) and the match probe: a
candidate against an incumbent on the same games, until the signal is clear."""

import pytest

from whitechapel.core.testing.present import present
from whitechapel.toy.toy import CHASERS, CONNECT_FOUR, GAME, PLAYERS
from whitechapel.train.diagnostics import match_probe
from whitechapel.train.matches.difference import Difference
from whitechapel.train.matches.match_job import MatchJob
from whitechapel.train.matches.matchup import Matchup
from whitechapel.train.matches.paired_rule import PairedRule
from whitechapel.train.matches.paired_test import CELL_SEEDS, PairedTest
from whitechapel.train.tally import Tally


class Scripted:
    """Stands in for the match player: each player's share of wins in the
    games it plays, by spec; records every job."""

    def __init__(self, shares: dict[str, float]):
        self.shares, self.jobs = shares, []

    def __call__(self, game, jobs: list[MatchJob], workers: int):
        for job in jobs:
            self.jobs.append(job)
            mine = job.firstSpec if job.firstSpec in self.shares else job.secondSpec
            seat = game.sides[0] if mine == job.firstSpec else game.sides[1]
            wins = round(self.shares[mine] * job.games)
            yield job, Tally(games=job.games, wins={seat.value: wins, seat.opponent.value: job.games - wins})


def against(*opponents: str, weights: tuple[float, ...] = (), seed: int = 0) -> Matchup:
    """A chaser candidate "new" against the incumbent "old", the opponents evenly unless weighted."""
    return Matchup(CHASERS, "new", "old", opponents, weights or (1.0,) * len(opponents), seed)


def test_a_clear_difference_stops_after_few_games():
    play = Scripted({"new": 0.9, "old": 0.3})
    result = PairedTest(PairedRule(batch=40, cap=400), play=play).run(GAME, against("greedy"))
    assert result.difference == Difference.better and result.candidate.games == 40
    assert result.stopped == "the signal was clear"


def test_no_difference_is_level_once_the_noise_is_small_or_at_the_cap():
    level = PairedTest(PairedRule(batch=100, margin=0.2, cap=1000), play=Scripted({"new": 0.5, "old": 0.5}))
    within = level.run(GAME, against("greedy"))
    assert within.difference == Difference.level and within.stopped == "level within the margin"
    capped = PairedTest(PairedRule(batch=40, margin=0.0, cap=120), play=Scripted({"new": 0.52, "old": 0.5}))
    result = capped.run(GAME, against("greedy"))
    assert result.difference == Difference.level and result.stopped == "the cap" and result.candidate.games == 120


def test_both_play_the_same_games_and_a_symmetric_pair_both_seats():
    play = Scripted({"new": 0.5, "old": 0.5})
    matchup = Matchup(PLAYERS, "new", "old", ("random",), (1.0,), 7)
    PairedTest(PairedRule(batch=20, margin=0.5), play=play).run(CONNECT_FOUR, matchup)
    seats = {(j.firstSpec, j.secondSpec, j.seed) for j in play.jobs}
    assert seats == {("new", "random", 7), ("old", "random", 7), ("random", "new", 7 + CELL_SEEDS),
                     ("random", "old", 7 + CELL_SEEDS)}  # fmt: skip


def test_a_cells_next_batch_goes_on_from_its_last_seed():
    play = Scripted({"new": 0.5, "old": 0.5})
    PairedTest(PairedRule(batch=10, margin=0.0, cap=20), play=play).run(GAME, against("greedy"))
    assert sorted({j.seed for j in play.jobs if j.secondSpec == "new"}) == [0, 10]


def test_each_batch_goes_to_the_opponents_by_their_weights():
    play = Scripted({"new": 0.5, "old": 0.5})
    test = PairedTest(PairedRule(batch=40, margin=0.0, cap=80), play=play)
    result = test.run(GAME, against("greedy", "random", weights=(3.0, 1.0)))
    assert result.candidate.games == present(result.incumbent).games == 80  # two batches each

    def played(player: str, opponent: str) -> int:
        return sum(j.games for j in play.jobs if (j.firstSpec, j.secondSpec) == (opponent, player))

    assert [played(player, "greedy") for player in ("new", "old")] == [60, 60]  # three quarters of the games
    assert [played(player, "random") for player in ("new", "old")] == [20, 20]


@pytest.mark.parametrize(
    ("candidate", "incumbent", "opponents", "weights"),
    [("new", "new", ("greedy",), (1.0,)), ("new", "old", ("greedy",), ()), ("new", "old", ("greedy",), (0.0,))],
)
def test_a_matchup_needs_two_players_and_a_positive_weight_per_opponent(candidate, incumbent, opponents, weights):
    with pytest.raises(ValueError):
        Matchup(CHASERS, candidate, incumbent, opponents, weights, 0)


def test_the_match_probe_plays_two_real_bots(capsys):
    players = ["--population", "player.chaser", "--candidate", "greedy", "--incumbent", "random"]
    match_probe.main(["--game", "toy", *players, "--opponents", "random", "--max-pairs", "40", "--workers", "1"])
    assert capsys.readouterr().out.startswith(("better", "level", "worse"))
