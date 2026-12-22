"""The paired test (train/diagnostics/paired_test.py) and the match probe: a
candidate against an incumbent on the same games, until the signal is clear."""

from whitechapel.toy.toy import CHASERS, CONNECT_FOUR, GAME, PLAYERS
from whitechapel.train.diagnostics import match_probe
from whitechapel.train.diagnostics.difference import Difference
from whitechapel.train.diagnostics.paired_test import Matchup, PairedTest
from whitechapel.train.matches.match_job import MatchJob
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


def test_a_clear_difference_stops_after_few_games():
    play = Scripted({"new": 0.9, "old": 0.3})
    result = PairedTest(batch=40, maxPairs=400, play=play).run(GAME, Matchup(CHASERS, "new", "old", ("greedy",), 0))
    assert result.difference == Difference.better and result.candidate.games == 40
    assert result.stopped == "the signal was clear"


def test_no_difference_is_level_once_the_noise_is_small_or_at_the_cap():
    level = PairedTest(batch=100, margin=0.2, maxPairs=1000, play=Scripted({"new": 0.5, "old": 0.5}))
    within = level.run(GAME, Matchup(CHASERS, "new", "old", ("greedy",), 0))
    assert within.difference == Difference.level and within.stopped == "level within the margin"
    capped = PairedTest(batch=40, margin=0.0, maxPairs=120, play=Scripted({"new": 0.52, "old": 0.5}))
    result = capped.run(GAME, Matchup(CHASERS, "new", "old", ("greedy",), 0))
    assert result.difference == Difference.level and result.stopped == "the cap" and result.candidate.games == 120


def test_both_play_the_same_games_and_a_symmetric_pair_both_seats():
    play = Scripted({"new": 0.5, "old": 0.5})
    PairedTest(batch=20, margin=0.5, play=play).run(CONNECT_FOUR, Matchup(PLAYERS, "new", "old", ("random",), 7))
    seats = {(j.firstSpec, j.secondSpec, j.seed) for j in play.jobs}
    assert seats == {("new", "random", 7), ("old", "random", 7), ("random", "new", 7 + 1_000_000),
                     ("random", "old", 7 + 1_000_000)}  # fmt: skip


def test_a_cells_next_batch_goes_on_from_its_last_seed():
    play = Scripted({"new": 0.5, "old": 0.5})
    PairedTest(batch=10, margin=0.0, maxPairs=20, play=play).run(GAME, Matchup(CHASERS, "new", "old", ("greedy",), 0))
    assert sorted({j.seed for j in play.jobs if j.secondSpec == "new"}) == [0, 10]


def test_the_match_probe_plays_two_real_bots(capsys):
    players = ["--population", "player.chaser", "--candidate", "greedy", "--incumbent", "random"]
    match_probe.main(["--game", "toy", *players, "--opponents", "random", "--max-pairs", "40", "--workers", "1"])
    assert capsys.readouterr().out.startswith(("better", "level", "worse"))
