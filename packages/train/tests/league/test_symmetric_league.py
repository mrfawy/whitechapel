"""A symmetric game's league (train/league/): one population, of the game's
first seat, whose roles train against that same population, every pair meeting
in both seatings, its table the population against itself, one deployment pick.
The two-sided league's tests (the toy chase's) are the rest of this folder."""

import functools
import re
from pathlib import Path

import numpy as np
import pytest

from packages.train.tests.league.fakes import CachedPolicies, FakeMatches, FakeTrainer
from packages.train.tests.league.helpers import transientPlayers
from thoth import agents
from thoth.agents.checkpoint import Checkpoint
from thoth.agents.networks import NetworkSpec
from thoth.core.seats import populations
from thoth.core.testing.present import present
from thoth.train import paths
from thoth.train.league.deployment import export
from thoth.train.league.league import League
from thoth.train.league.league_config import LeagueConfig
from thoth.train.league.league_ratings import LeagueRatings
from thoth.train.league.league_side import LeagueSide
from thoth.train.league.league_workers import LeagueWorkers
from thoth.train.league.match_totals import MatchTotals
from thoth.train.league.models import Match, Role
from thoth.train.league.payoff_table import PayoffTable
from thoth.train.league.registry import Registry
from thoth.train.league.standings import standings
from thoth.train.side_roles import SideRoles
from toychase.tictactoe_side import TicTacToeSide
from toychase.toy import TICTACTOE

CROSS, NOUGHT = TicTacToeSide.cross, TicTacToeSide.nought
EVAL_GAMES = 9  # a pair's match: 5 games with one first, 4 with the other
SHAPE = NetworkSpec.of("mlp", hidden=8)  # the board has no graph


def strength(spec: str) -> float:
    """A hidden strength: the random bot 0, a snapshot its generation, the base network 0.5."""
    found = re.search(r"-g(\d+)", spec)
    return float(found.group(1)) if found else (0.0 if spec == "random" else 0.5)


def firstSeatsShare(cross: str, nought: str) -> float:
    """The cross player's share of a match: logistic in the strengths, the same from either seat."""
    return 1.0 / (1.0 + np.exp(strength(nought) - strength(cross)))


def symmetricLeague(tmp_path: Path, base: str | None = None, **config) -> tuple[League, FakeTrainer]:
    """A league of the toy tic-tac-toe with scripted matches and training, its
    registry open, and its trainer, which keeps its calls; its base `base`
    (default: a saved network; "new": a new flat one)."""
    if base is None:
        saved = tmp_path / "base" / "cross.pt"
        Checkpoint.new(TICTACTOE, CROSS, SHAPE, {"run": "base"}).save(saved)
        base = str(saved)
    side = LeagueSide(roles=SideRoles(pool=("random",)), base=base, network=SHAPE, mainBudget=100, exploiterBudget=50)
    leagueConfig = LeagueConfig(
        name="ttt",
        location=tmp_path / "league",
        evalGames=EVAL_GAMES,
        poolGames=0,
        parallelRuns=1,
        progressPlots=False,
        sides={CROSS.value: side},
        **config,
    )
    registry = Registry(paths.registryPath(leagueConfig.folder))
    policies = CachedPolicies(functools.partial(agents.makePolicy, TICTACTOE))
    trainer, matches = FakeTrainer(tmp_path / "runs"), FakeMatches(firstSeatsShare)
    trainer.matches = matches  # a run's last evaluation is the league's games too
    workers = LeagueWorkers(trainer, matches, policies)
    return League(leagueConfig, registry, TICTACTOE, workers), trainer


def test_a_generation_trains_one_populations_three_roles_against_that_same_population(tmp_path):
    league, trainer = symmetricLeague(tmp_path)
    league.run(generations=1)
    calls = trainer.calls
    assert [(call.side, call.role) for call in calls] == [(CROSS, role) for role in Role]
    assert {player.side for player in league.registry.population.players()} == {CROSS.value}
    main, exploiter, _ = calls
    population = {player.spec for player in league.registry.population.players()}
    assert all(opponent.spec in population for call in calls for opponent in call.opponents)  # self-play
    newMain = league.registry.population.latestChampion(CROSS, Role.main)
    assert newMain is not None and [opponent.spec for opponent in exploiter.opponents] == [newMain.spec]
    assert [opponent.spec for opponent in main.opponents] == ["random"]  # the start mix: the pool alone


def test_a_symmetric_league_from_a_new_base_starts_its_one_population_from_a_new_network(tmp_path):
    league, trainer = symmetricLeague(tmp_path, base="new")
    league.run(generations=1)
    base = Checkpoint.load(tmp_path / "league" / "base" / "cross.pt")
    assert (base.side, base.network) == (CROSS.value, SHAPE)
    main = next(call for call in trainer.calls if call.role == Role.main)
    assert main.config.start == str(tmp_path / "league" / "base" / "cross.pt")


def test_a_runs_games_against_an_opponent_are_shared_between_the_seats(tmp_path):
    league, _ = symmetricLeague(tmp_path)
    league.run(generations=1)
    r = league.registry
    totals = MatchTotals(r.matches.all())
    for response in r.generations.responses():
        snapshot = present(response.championId) if response.championId is not None else None
        byOpponent: dict[int, list[int]] = {}
        for m in r.generations.runMatches(response.id):
            byOpponent.setdefault(m.opponentId, []).append(m.games)
        assert byOpponent and all(len(games) == 2 and abs(games[0] - games[1]) <= 1 for games in byOpponent.values())
        if snapshot is not None:  # joined: its games are its matches, from each seat
            for opponent, games in byOpponent.items():
                assert sorted((totals.seated(snapshot, opponent), totals.seated(opponent, snapshot))) == sorted(games)
    assert all(m.firstId != m.secondId for m in r.matches.all())  # nobody plays itself


def test_its_standings_and_its_pick_are_one_populations(tmp_path):
    league, _ = symmetricLeague(tmp_path)
    league.run(generations=1)
    text = standings(league.registry, populations(TICTACTOE), league.config.worstCaseGames)
    assert "cross:   rating" in text and "nought:" not in text
    summary = export(league.registry, populations(TICTACTOE), tmp_path / "deploy", league.config.worstCaseGames)
    assert sorted(path.name for path in (tmp_path / "deploy").glob("*.pt")) == ["cross.pt"]
    assert summary.splitlines()[1].startswith("cross: ")


def test_a_populations_table_against_itself_is_even_on_its_diagonal_and_its_cells_add_to_one():
    a, b, c = transientPlayers(CROSS, 3, firstId=1)
    # a beats b 3 games in 4 from either seat; b and c are even; c beats a
    played = [
        Match(firstId=a.id, secondId=b.id, games=2, firstWins=2.0, metricHits=0, seed=0),
        Match(firstId=b.id, secondId=a.id, games=2, firstWins=1.0, metricHits=0, seed=1),
        Match(firstId=b.id, secondId=c.id, games=2, firstWins=1.0, metricHits=0, seed=2),
        Match(firstId=c.id, secondId=a.id, games=2, firstWins=1.5, metricHits=0, seed=3),  # a draw counts half
    ]
    table = PayoffTable.of([a, b, c], [a, b, c], played)
    assert np.diag(table.wins).tolist() == [0.5, 0.5, 0.5]
    assert table.wins + table.wins.T == pytest.approx(np.ones((3, 3)))
    assert table.wins[0, 1] == 0.75 and table.wins[2, 0] == 0.75


def test_its_ratings_are_one_populations_from_both_seats(tmp_path):
    league, _ = symmetricLeague(tmp_path)
    league.run(generations=1)
    r = league.registry
    ratings = LeagueRatings.of(r, CROSS)
    players = r.population.players(CROSS)
    assert all(ratings.rating(p) is not None for p in players)
    # the league exploiter (generation 1's strength) wins 4 of its 5 games as cross and 3 of its 4 as nought
    # against the random bot, the pinned one
    exploiter = next(p for p in players if p.role == Role.leagueExploiter)
    assert present(ratings.rating(exploiter)).value > present(ratings.rating(players[0])).value == 0.0
