"""The league's verdicts (doc/rl-review.md R6.4): each generation's, its new
main against the best earlier main on the fixed pool (pool_judge.py), and each
run's, its end network against its start network on its opponents (run_judge.py)."""

import pytest

from packages.train.tests.league.fakes import FakeMatches
from packages.train.tests.league.helpers import (
    POPULATIONS,
    byStrength,
    callsOf,
    generationOf,
    isMain,
    laterChampionsAreStronger,
    mixOf,
    networkVsBots,
    newLeague,
)
from whitechapel.core.population import Population, population
from whitechapel.core.testing.present import present
from whitechapel.toy.toy import CHASERS, GAME, RUNNERS
from whitechapel.train.league import match_seeds
from whitechapel.train.league.models import Player, Role
from whitechapel.train.league.progress import pool
from whitechapel.train.league.registry import Registry
from whitechapel.train.matches.difference import Difference
from whitechapel.train.matches.match_job import MatchJob


def mainOf(r: Registry, generation: int, players: Population) -> Player:
    return r.players.player(present(present(r.generations.response(generation, players)).championId))


def verdictGames(r: Registry, generation: int, player: Player) -> list[tuple[int, int, int]]:
    """The player's games of a generation's verdict, as (pool player, seed from its cell's first, games)."""
    games = []
    for o in pool(GAME, r, population(GAME, player.population)):
        first = player.population == RUNNERS.name  # the toy's runners take the first seat
        start = match_seeds.poolSeed(generation, o.id, first=first)
        pair = (player.id, o.id) if first else (o.id, player.id)
        games += [
            (o.id, m.seed - start, m.games)
            for m in r.matches.all()
            if (m.firstId, m.secondId) == pair and start <= m.seed < start + match_seeds.POOL_CELL_SEEDS
        ]
    return sorted(games)


def test_the_first_generations_main_is_measured_alone_on_the_fixed_pool_until_precise(tmp_path):
    lg = newLeague(tmp_path, score=byStrength(laterChampionsAreStronger), poolBatch=20, poolMargin=0.1, poolCap=200)
    lg.run(generations=1)
    r = lg.registry
    for players in POPULATIONS:
        main = mainOf(r, 1, players)
        verdict = present(r.poolVerdicts.of(1, players))
        assert (verdict.candidateId, verdict.incumbentId, verdict.result) == (main.id, None, Difference.level)
        assert verdict.stopped == "precise enough" and present(verdict.noise) <= 0.1
        played = verdictGames(r, 1, main)  # league matches, on the generation's seeds for the pool
        assert sum(games for *_, games in played) == present(verdict.candidateGames) > 20  # batches of 20
        assert {o for o, *_ in played} == {o.id for o in pool(GAME, r, players)}  # every pool player
        answer = present(r.poolVerdicts.answer(1, players))
        assert answer.incumbent is None and answer.candidate.games == verdict.candidateGames


def holdingWorse(runner: str, chaser: str) -> float:
    """The runner's share: a chaser main of generation g concedes 0.2 g of its
    games, whoever it plays (each generation's main holds worse than the last);
    otherwise networks beat bots as networkVsBots says."""
    if isMain(chaser):
        return 0.2 * present(generationOf(chaser))
    return networkVsBots(runner, chaser)


def test_a_later_main_is_judged_against_the_best_earlier_main_on_the_same_games(tmp_path):
    lg = newLeague(
        tmp_path, score=holdingWorse, poolBatch=40, poolCap=400, mainExploiters=False, leagueExploiters=False
    )
    lg.run(generations=3)
    r = lg.registry
    second, third = present(r.poolVerdicts.of(2, CHASERS)), present(r.poolVerdicts.of(3, CHASERS))
    first = mainOf(r, 1, CHASERS)
    assert (second.candidateId, second.incumbentId) == (mainOf(r, 2, CHASERS).id, first.id)
    # the incumbent is the earlier main with the best worst case: generation 1's, not the latest
    assert (third.candidateId, third.incumbentId) == (mainOf(r, 3, CHASERS).id, first.id)
    assert (third.result, third.stopped) == (Difference.worse, "the signal was clear")
    assert present(third.candidateGames) == present(third.incumbentGames) == 40
    candidate, incumbent = (verdictGames(r, 3, player) for player in (mainOf(r, 3, CHASERS), first))
    assert candidate == incumbent and len(candidate) == len(pool(GAME, r, CHASERS))  # the same games, every pool player


def crashInTheSecondBatchOfGenerationTwosVerdict(job: MatchJob, played: int) -> bool:
    """A game of generation 2's verdict past the first of its cell: its second batch."""
    start, end = match_seeds.poolSeed(2, 0, first=True), match_seeds.poolSeed(3, 0, first=True)
    return start <= job.seed < end and (job.seed - start) % match_seeds.POOL_CELL_SEEDS > 0


def test_a_verdict_interrupted_by_a_crash_goes_on_from_its_recorded_games_with_the_same_pair(tmp_path):
    crashing = FakeMatches(networkVsBots, failAt=crashInTheSecondBatchOfGenerationTwosVerdict)
    lg = newLeague(
        tmp_path, play=crashing, poolBatch=10, poolMargin=0.0, poolCap=40, mainExploiters=False, leagueExploiters=False
    )
    with pytest.raises(RuntimeError, match="match crashed"):
        lg.run(generations=2)
    r = lg.registry
    started = present(r.poolVerdicts.of(2, RUNNERS))
    assert started.result is None and started.incumbentId == mainOf(r, 1, RUNNERS).id
    r.close()

    lg = newLeague(
        tmp_path,
        score=networkVsBots,
        trainer=lg.fakeTrainer,
        poolBatch=10,
        poolMargin=0.0,
        poolCap=40,
        mainExploiters=False,
        leagueExploiters=False,
    )
    lg.run(generations=1)  # the second generation, resumed
    r = lg.registry
    verdict = present(r.poolVerdicts.of(2, RUNNERS))
    assert (verdict.id, verdict.incumbentId) == (started.id, started.incumbentId) and verdict.stopped == "the cap"
    candidate = verdictGames(r, 2, mainOf(r, 2, RUNNERS))
    incumbent = verdictGames(r, 2, mainOf(r, 1, RUNNERS))
    assert sum(g for *_, g in candidate) == sum(g for *_, g in incumbent) == 40  # no game twice, none missing
    seeds = [(o, seed) for o, seed, _ in candidate]
    assert len(seeds) == len(set(seeds))


def test_every_run_is_judged_its_end_network_against_its_start_on_its_own_opponents(tmp_path):
    trained = byStrength(lambda spec: 3.0 if "/runs/" in spec else 0.0)  # a run's end network is much stronger
    lg = newLeague(tmp_path, score=trained, runBatch=20, runCap=200)
    lg.run(generations=1)
    r = lg.registry
    for call in lg.fakeTrainer.calls:
        response = present(r.generations.response(1, call.population, call.role))
        opponents = r.generations.opponents(response.id)
        assert {r.players.player(i).spec: w for i, w in opponents.items()} == mixOf(call)  # the mix it trained against
        assert (response.result, response.verdictGames) == (Difference.better, 20)  # clear after one batch
        assert present(response.endRate) > present(response.startRate)
        end, start = present(response.path), response.init
        assert any(end in pair for pair in lg.fakeMatches.calls)  # the end network played ...
        assert any(start in pair for pair in lg.fakeMatches.calls)  # ... and so did its start


class RecordedGames(FakeMatches):
    """FakeMatches that also records the games of the runs' verdicts, by their
    players' specs in seat order."""

    def __init__(self, score):
        super().__init__(score)
        self.games: dict[tuple[str, str], int] = {}

    def __call__(self, game, jobs, workers):
        for job in (job for job in jobs if job.seed >= match_seeds.runSeed(0)):
            pair = (job.firstSpec, job.secondSpec)
            self.games[pair] = self.games.get(pair, 0) + job.games
        yield from super().__call__(game, jobs, workers)


def test_a_runs_verdict_plays_each_opponent_by_its_weight(tmp_path):
    play = RecordedGames(networkVsBots)
    lg = newLeague(
        tmp_path, play=play, runBatch=40, runMargin=0.0, runCap=40, mainExploiters=False, leagueExploiters=False
    )
    lg.run(generations=1)
    main = present(lg.registry.generations.response(1, RUNNERS))
    [call] = [c for c in callsOf(lg.fakeTrainer, Role.main) if c.population == RUNNERS]
    weights = mixOf(call)  # the chasers' Nash mix: greedy 70%, random 30%
    assert len(weights) == 2 and present(main.verdictGames) == 40
    for player in (present(main.path), main.init):  # the runner takes the first seat
        played = {second: games for (first, second), games in play.games.items() if first == player}
        assert played == {spec: pytest.approx(40 * weight, abs=1) for spec, weight in weights.items()}
