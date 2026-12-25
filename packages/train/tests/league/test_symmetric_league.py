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
from thoth.train import paths
from thoth.train.league.deployment import export
from thoth.train.league.league import League
from thoth.train.league.league_config import LeagueConfig
from thoth.train.league.league_side import LeagueSide
from thoth.train.league.league_workers import LeagueWorkers
from thoth.train.league.match_totals import MatchTotals
from thoth.train.league.meta_game import MetaGame
from thoth.train.league.models import Match, Role
from thoth.train.league.progress import exploitability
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
        supportGames=0,
        poolGames=0,
        parallelRuns=1,
        progressPlots=False,
        sides={CROSS.value: side},
        **config,
    )
    registry = Registry(paths.registryPath(leagueConfig.folder))
    policies = CachedPolicies(functools.partial(agents.makePolicy, TICTACTOE))
    trainer = FakeTrainer(tmp_path / "runs")
    workers = LeagueWorkers(trainer, FakeMatches(firstSeatsShare), policies)
    return League(leagueConfig, registry, TICTACTOE, workers), trainer


def test_a_generation_trains_one_populations_three_roles_against_that_same_population(tmp_path):
    league, trainer = symmetricLeague(tmp_path)
    league.run(generations=1)
    calls = trainer.calls
    assert [(call.side, call.role) for call in calls] == [(CROSS, role) for role in Role]
    assert {player.side for player in league.registry.population.players(activeOnly=False)} == {CROSS.value}
    main, exploiter, _ = calls
    population = {player.spec for player in league.registry.population.players(activeOnly=False)}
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


def test_every_pair_meets_in_both_seatings_the_games_shared(tmp_path):
    league, _ = symmetricLeague(tmp_path)
    league.run(generations=1)
    players = league.registry.population.players()
    totals = MatchTotals(league.registry.matches.all())
    for one in players:
        for other in (player for player in players if player.id != one.id):
            assert sorted((totals.seated(one.id, other.id), totals.seated(other.id, one.id))) == [4, 5]
            assert totals.record(one.id, other.id).games == EVAL_GAMES
    assert all(m.firstId != m.secondId for m in league.registry.matches.all())  # nobody plays itself


def test_its_standings_and_its_pick_are_one_populations(tmp_path):
    league, _ = symmetricLeague(tmp_path)
    league.run(generations=1)
    text = standings(league.registry, populations(TICTACTOE))
    assert "cross:   rating" in text and "nought:" not in text
    summary = export(league.registry, populations(TICTACTOE), tmp_path / "deploy")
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
    table = MetaGame.of([a, b, c], [a, b, c], played)
    assert np.diag(table.wins).tolist() == [0.5, 0.5, 0.5]
    assert table.wins + table.wins.T == pytest.approx(np.ones((3, 3)))
    assert table.wins[0, 1] == 0.75 and table.wins[2, 0] == 0.75 and table.worstCase(a) == 0.25
    equilibrium = table.solve()
    assert list(equilibrium.weights) == [CROSS.value] and sum(equilibrium.weights[CROSS.value].values()) == 1.0
    assert equilibrium.value == pytest.approx(0.5)  # a symmetric game is even under its equilibrium


def test_its_exploitability_is_the_league_exploiters_gain_over_its_own_mix_even_against_itself(tmp_path):
    league, _ = symmetricLeague(tmp_path)
    league.run(generations=1)
    # the start mix is the random bot alone, even against itself; the league exploiter (generation 1's strength)
    # wins 4 of its 5 games as cross and 3 of its 4 as nought against it
    assert exploitability(TICTACTOE, league.registry) == [(1, pytest.approx(7 / 9 - 0.5))]
