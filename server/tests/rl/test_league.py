"""The self-play league (training/league): PSRO with a Nash meta-solver, and per
side a main and an exploiter.

The meta-solver (nash, meta_game), the registry, a main's opponent mix
(mixes.mainMix), the league loop with scripted matches and training
(tests/rl/league_fakes), its records, the CLI, and the opponent mix
(PolicyMix). No test trains a network."""

import math
import pickle
import random
import re
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from sqlalchemy.exc import IntegrityError

pytest.importorskip("tianshou")  # needs the train group

from rl import checkpoints
from rl.env import WhitechapelEnv
from rl.networks import NetworkSpec, build
from rl.policies import PolicyMix, make, names
from rl.side import Side
from tests.rl.league_fakes import CachedPolicies, FakeMatches, FakeTrainer, FixedPolicy, specOf
from training import train
from training.league import __main__ as cli
from training.league import league as leagueModule
from training.league import league_config, matches, nash
from training.league.deployment import deploymentScores, export
from training.league.equilibrium import Equilibrium
from training.league.league import MIN_WEIGHT, League
from training.league.league_config import LeagueConfig
from training.league.matches import play as playRealMatch  # before any test replaces matches.play
from training.league.meta_game import MetaGame
from training.league.mixes import mainMix
from training.league.models import BestResponse, Generation, Match, Player, PlayerKind, Role
from training.league.paths import SERVER, portable
from training.league.registry import Registry
from training.league.standings import standings

# ---------- fixtures and helpers ----------


@pytest.fixture(autouse=True)
def tensorBoardInTmp(tmp_path, monkeypatch):
    """League runs write their TensorBoard scalars under tmp_path, never training/logs/tb."""
    monkeypatch.setattr(train, "TB_LOGS", tmp_path / "tb")


def isNetwork(spec: str) -> bool:
    return spec.endswith(".pt")


def generationOf(spec: str) -> int | None:
    """The generation whose (fake) training produced this checkpoint; None: not a snapshot."""
    found = re.search(r"-g(\d+)(-exploiter)?-(jack|police)/last\.pt$", spec)
    return int(found.group(1)) if found else None


def isExploiter(spec: str) -> bool:
    """Whether this checkpoint is an exploiter's snapshot (fake training)."""
    return re.search(r"-g\d+-exploiter-(jack|police)/last\.pt$", spec) is not None


def evenScore(jack: str, police: str) -> float:
    return 0.5


# Matching pennies between two Jack bots and the two police bots; the other two
# Jack bots never win. Its equilibrium (unique): Jack evasive 40%, wander 60%;
# police random 30%, heuristic 70%; Jack wins 48%.
PENNIES = {
    ("evasive", "random"): 0.9,
    ("evasive", "heuristic"): 0.3,
    ("wander", "random"): 0.2,
    ("wander", "heuristic"): 0.6,
}


def penniesScore(jack: str, police: str) -> float:
    """Matching pennies among the bots; anything with a network is even."""
    if isNetwork(jack) or isNetwork(police):
        return 0.5
    return PENNIES.get((jack, police), 0.0)


def byStrength(strength: Callable[[str], float]) -> Callable[[str, str], float]:
    """A score from hidden strengths: Jack's share is logistic in the difference."""

    def score(jack: str, police: str) -> float:
        return 1.0 / (1.0 + math.exp(strength(police) - strength(jack)))

    return score


def laterChampionsAreStronger(spec: str) -> float:
    """A hidden strength: bots 0, imports 0.5, a snapshot its generation."""
    generation = generationOf(spec)
    if generation is not None:
        return float(generation)
    return 0.5 if isNetwork(spec) else 0.0


def newLeague(
    tmp_path: Path,
    monkeypatch,
    score=penniesScore,
    play: FakeMatches | None = None,
    trainer: FakeTrainer | None = None,
    name: str = "test",
    **config,
) -> League:
    """A league in tmp_path/league with scripted matches and training, making
    each player's policy once. The fakes are on `.play` and `.fakeTrainer`, the
    log lines on `.lines`."""
    play = play or FakeMatches(score)
    monkeypatch.setattr(matches, "play", play)
    monkeypatch.setattr(leagueModule, "make", CachedPolicies())
    trainer = trainer or FakeTrainer(tmp_path / "runs")
    config.setdefault("evalGames", 10)
    config.setdefault("network", NetworkSpec(hidden=8))
    lines: list[str] = []
    league = League(LeagueConfig(name=name, dir=tmp_path / "league", **config), trainer=trainer, log=lines.append)
    league.play, league.fakeTrainer, league.lines = play, trainer, lines
    return league


def saveCheckpoint(path: Path, side: Side, hidden: int = 8, layers: int = 2) -> Path:
    """A GNN checkpoint with random weights, as a training run would save it."""
    env = WhitechapelEnv()
    actor, critic = build("gnn", side, env.observation_space(side), env.action_space(side).n, hidden, layers)
    checkpoints.save(path, side, actor, critic, "gnn", hidden, layers, {"run": path.parent.name})
    return path


def networks(registry: Registry, side: Side, activeOnly: bool = True) -> list[Player]:
    return [p for p in registry.players(side, activeOnly=activeOnly) if p.kind == PlayerKind.network]


def champions(registry: Registry, generation: int) -> list[Player]:
    """Every snapshot a generation added (mains and exploiters)."""
    return [p for p in registry.players(activeOnly=False) if p.generation == generation]


def callsOf(trainer: FakeTrainer, role: Role) -> list:
    return [c for c in trainer.calls if c.role == role]


def mixOf(call) -> dict:
    """A training call's opponent mix, by spec."""
    return dict(zip((specOf(m) for m in call.mix.members), call.mix.weights, strict=False))


def weightsNow(registry: Registry, side: Side) -> dict:
    """The stored weights of a side's active players, by spec (values, not live objects)."""
    return {p.spec: p.weight for p in registry.players(side)}


def solveNow(registry: Registry) -> Equilibrium:
    return MetaGame.of(registry.players(Side.jack), registry.players(Side.police), registry.matches()).solve()


def addSnapshot(
    registry: Registry, generation: int, side: Side, role: Role, run: str, parent: Player | None = None
) -> Player:
    """A finished training run of a generation that joined the population, as the league records one."""
    response = registry.startResponse(
        generation, side, role, parent.id if parent else None, parent.path if parent else "plain.pt"
    )
    registry.finishResponse(response.id, run, f"{run}/last.pt", 0.5, 0.1)
    return registry.addChampion(registry.response(generation, side, role))


def addChampion(
    registry: Registry, side: Side, run: str, role: Role = Role.main, parent: Player | None = None
) -> Player:
    """A snapshot of a new generation (one finished generation per call)."""
    generation = registry.openGeneration()
    champion = addSnapshot(registry, generation.id, side, role, run, parent)
    registry.finishGeneration(generation.id, 0.5)
    return champion


def transientPlayers(side: Side, count: int, firstId: int) -> list[Player]:
    """Players outside any database: MetaGame only needs their ids."""
    return [Player(id=firstId + i, side=side, kind=PlayerKind.bot, name=f"{side.value}-{i}") for i in range(count)]


def matchesOf(jacks: list[Player], police: list[Player], wins, games: int = 100) -> list[Match]:
    """One match per pair with Jack's share of the games from `wins[j][p]`."""
    return [
        Match(jackId=jack.id, policeId=cop.id, games=games, jackWins=round(wins[j][p] * games), arrests=0, seed=0)
        for j, jack in enumerate(jacks)
        for p, cop in enumerate(police)
    ]


def metaGameOf(wins) -> MetaGame:
    jacks = transientPlayers(Side.jack, len(wins), firstId=1)
    police = transientPlayers(Side.police, len(wins[0]), firstId=100)
    return MetaGame.of(jacks, police, matchesOf(jacks, police, wins))


ROCK_PAPER_SCISSORS = [[0.5, 1.0, 0.0], [0.0, 0.5, 1.0], [1.0, 0.0, 0.5]]

PENNIES_TABLE = [[0.9, 0.3], [0.2, 0.6]]


# ---------- 1. nash.solve ----------


def test_nash_of_rock_paper_scissors_is_uniform_with_value_one_half():
    jackMix, policeMix, value = nash.solve(ROCK_PAPER_SCISSORS)
    assert jackMix == pytest.approx([1 / 3] * 3)
    assert policeMix == pytest.approx([1 / 3] * 3)
    assert value == pytest.approx(0.5)


def test_nash_of_matching_pennies_mixes_by_the_payoffs():
    jackMix, policeMix, value = nash.solve(PENNIES_TABLE)
    assert jackMix == pytest.approx([0.4, 0.6])
    assert policeMix == pytest.approx([0.3, 0.7])
    assert value == pytest.approx(0.48)


def test_nash_gives_a_dominated_row_and_column_no_weight():
    wins = [
        [0.8, 0.6],  # Jack 0 beats Jack 1 against every police player
        [0.3, 0.2],
    ]  # police 1 beats police 0 against every Jack
    jackMix, policeMix, value = nash.solve(wins)
    assert jackMix == pytest.approx([1.0, 0.0])
    assert policeMix == pytest.approx([0.0, 1.0])
    assert value == pytest.approx(0.6)


def test_nash_ignores_a_dominated_row_added_to_rock_paper_scissors():
    jackMix, policeMix, value = nash.solve(ROCK_PAPER_SCISSORS + [[0.4, 0.4, 0.4]])
    assert jackMix == pytest.approx([1 / 3, 1 / 3, 1 / 3, 0.0])
    assert policeMix == pytest.approx([1 / 3] * 3)
    assert value == pytest.approx(0.5)


@pytest.mark.parametrize("seed, shape", [(0, (3, 5)), (1, (4, 2)), (2, (6, 6)), (3, (1, 4)), (4, (5, 1))])
def test_nash_mixes_are_distributions(seed, shape):
    wins = np.random.default_rng(seed).random(shape)
    jackMix, policeMix, value = nash.solve(wins)
    assert jackMix.shape == (shape[0],) and policeMix.shape == (shape[1],)
    assert (jackMix >= 0).all() and (policeMix >= 0).all()
    assert jackMix.sum() == pytest.approx(1.0) and policeMix.sum() == pytest.approx(1.0)
    assert 0.0 <= value <= 1.0


@pytest.mark.parametrize("seed, shape", [(10, (3, 5)), (11, (4, 4)), (12, (7, 3))])
def test_nash_value_is_the_saddle_point_of_both_mixes(seed, shape):
    """Jack's maximin equals the police's minimax (von Neumann): Jack's mix
    guarantees the value against every police player, the police's mix holds
    every Jack to it, and the value is x · W · y."""
    wins = np.random.default_rng(seed).random(shape)
    jackMix, policeMix, value = nash.solve(wins)
    assert jackMix @ wins @ policeMix == pytest.approx(value, abs=1e-7)
    assert (jackMix @ wins).min() == pytest.approx(value, abs=1e-7)  # Jack's guarantee
    assert (wins @ policeMix).max() == pytest.approx(value, abs=1e-7)  # what the police concede


def test_nash_of_a_one_by_one_game():
    jackMix, policeMix, value = nash.solve([[0.7]])
    assert jackMix == pytest.approx([1.0]) and policeMix == pytest.approx([1.0])
    assert value == pytest.approx(0.7)


def test_nash_value_ignores_copies_of_a_row():
    _, _, value = nash.solve(PENNIES_TABLE)
    _, policeMix, copied = nash.solve(PENNIES_TABLE + [PENNIES_TABLE[0], PENNIES_TABLE[0]])
    assert copied == pytest.approx(value)
    assert policeMix == pytest.approx([0.3, 0.7])


# ---------- 2. MetaGame ----------


def test_meta_game_aggregates_every_match_of_a_pair():
    jacks, police = transientPlayers(Side.jack, 1, 1), transientPlayers(Side.police, 2, 10)
    played = [
        Match(jackId=1, policeId=10, games=10, jackWins=7, arrests=0, seed=1),
        Match(jackId=1, policeId=10, games=4, jackWins=0, arrests=4, seed=2),
        Match(jackId=1, policeId=11, games=5, jackWins=5, arrests=0, seed=3),
    ]
    table = MetaGame.of(jacks, police, played)
    assert table.jacks == jacks and table.police == police
    assert table.wins == pytest.approx(np.array([[7 / 14, 1.0]]))


def test_a_new_best_response_gains_what_it_wins_beyond_its_sides_mix():
    a, b, new = transientPlayers(Side.jack, 3, 1)
    x, y, cop = transientPlayers(Side.police, 3, 10)
    wins = [
        [0.6, 0.2, 0.1],  # a
        [0.3, 0.5, 0.3],  # b
        [0.8, 0.6, 0.5],
    ]  # new: 0.7 against the police mix
    table = MetaGame.of([a, b, new], [x, y, cop], matchesOf([a, b, new], [x, y, cop], wins))
    mix = {a.id: 0.5, b.id: 0.5, new.id: 0.0, x.id: 0.5, y.id: 0.5, cop.id: 0.0}
    # Jack's mix wins 0.4 against the police mix: the new Jack gains 0.7 - 0.4
    assert table.gain(new, mix) == pytest.approx(0.3)
    # the new police hold Jack's mix to 0.2 (win 0.8); the police mix wins 0.6
    assert table.gain(cop, mix) == pytest.approx(0.2)
    assert table.gain(a, mix) == pytest.approx(0.0)  # a member of the mix gains nothing on it


def test_meta_game_ignores_matches_of_players_outside_it():
    jacks, police = transientPlayers(Side.jack, 1, 1), transientPlayers(Side.police, 1, 10)
    played = [
        Match(jackId=1, policeId=10, games=10, jackWins=3, arrests=0, seed=1),
        Match(jackId=1, policeId=99, games=10, jackWins=10, arrests=0, seed=2),
    ]  # a retired player
    assert MetaGame.of(jacks, police, played).wins.tolist() == [[0.3]]


def test_meta_game_needs_every_pair_to_have_played():
    jacks, police = transientPlayers(Side.jack, 2, 1), transientPlayers(Side.police, 1, 10)
    played = [Match(jackId=1, policeId=10, games=10, jackWins=3, arrests=0, seed=1)]
    with pytest.raises(ValueError, match="jack-1 and police-0 haven't played"):
        MetaGame.of(jacks, police, played)


def test_meta_game_solve_gives_nash_averaging_ratings_by_player_id():
    wins = PENNIES_TABLE + [[0.1, 0.1]]  # a third, weak Jack
    table = metaGameOf(wins)
    equilibrium = table.solve()
    jackMix, policeMix, value = nash.solve(table.wins)
    assert equilibrium.value == pytest.approx(value) == pytest.approx(0.48)
    assert equilibrium.weights[Side.jack] == pytest.approx({1: 0.4, 2: 0.6, 3: 0.0})
    assert equilibrium.weights[Side.police] == pytest.approx({100: 0.3, 101: 0.7})
    # Jack's rating: his win rate against the police mix; the police's: theirs against Jack's mix
    assert list(equilibrium.ratings[Side.jack].values()) == pytest.approx(list(table.wins @ policeMix))
    assert list(equilibrium.ratings[Side.police].values()) == pytest.approx(list(1.0 - jackMix @ table.wins))
    assert equilibrium.ratings[Side.jack] == pytest.approx({1: 0.48, 2: 0.48, 3: 0.1})
    assert equilibrium.ratings[Side.police] == pytest.approx({100: 0.52, 101: 0.52})


def test_meta_game_ratings_ignore_copies_of_a_weak_player():
    """Nash averaging, unlike Elo: beating a weak player, or copies of it, earns nothing."""
    before = metaGameOf(PENNIES_TABLE + [[0.1, 0.1]]).solve()
    after = metaGameOf(PENNIES_TABLE + [[0.1, 0.1], [0.1, 0.1], [0.1, 0.1]]).solve()  # two copies of Jack 3
    assert after.value == pytest.approx(before.value)
    for side in Side:
        for id, rating in before.ratings[side].items():
            assert after.ratings[side][id] == pytest.approx(rating)
            assert after.weights[side][id] == pytest.approx(before.weights[side][id])
    assert after.weights[Side.jack][4] == pytest.approx(0.0) and after.weights[Side.jack][5] == pytest.approx(0.0)


def test_meta_game_ratings_ignore_copies_of_a_weak_police_player():
    before = metaGameOf([[0.9, 0.3, 0.95], [0.2, 0.6, 0.9]]).solve()  # police 102 loses to everyone
    after = metaGameOf([[0.9, 0.3, 0.95, 0.95], [0.2, 0.6, 0.9, 0.9]]).solve()
    for side in Side:
        for id, rating in before.ratings[side].items():
            assert after.ratings[side][id] == pytest.approx(rating)
    assert after.weights[Side.police][103] == pytest.approx(0.0)


def test_meta_game_win_rate_is_the_players_own_share_on_either_side():
    table = metaGameOf(PENNIES_TABLE)
    [evasive, wander], [randomPolice, heuristicPolice] = table.jacks, table.police
    assert table.winRate(evasive, randomPolice) == pytest.approx(0.9)
    assert table.winRate(wander, heuristicPolice) == pytest.approx(0.6)
    assert table.winRate(randomPolice, evasive) == pytest.approx(0.1)  # the police's share: 1 - Jack's
    assert table.winRate(heuristicPolice, evasive) == pytest.approx(0.7)
    assert table.winRate(heuristicPolice, wander) == pytest.approx(0.4)


def test_meta_game_worst_case_is_the_lowest_win_rate_against_any_opponent():
    table = metaGameOf(PENNIES_TABLE)
    [evasive, wander], [randomPolice, heuristicPolice] = table.jacks, table.police
    assert table.worstCase(evasive) == pytest.approx(0.3)  # against the heuristic police
    assert table.worstCase(wander) == pytest.approx(0.2)  # against the random police
    assert table.worstCase(randomPolice) == pytest.approx(0.1)  # against evasive
    assert table.worstCase(heuristicPolice) == pytest.approx(0.4)  # against wander


# ---------- 3. Registry ----------


def test_registry_players_are_unique_per_side_and_a_failed_insert_rolls_back(tmp_path):
    r = Registry(tmp_path / "league.sqlite")
    r.addPlayer(Side.jack, PlayerKind.bot, "random")
    r.addPlayer(Side.police, PlayerKind.bot, "random")  # the same name on the other side
    with pytest.raises(IntegrityError):
        r.addPlayer(Side.jack, PlayerKind.network, "random", path="x.pt")
    assert [p.name for p in r.players(activeOnly=False)] == ["random", "random"]
    r.addPlayer(Side.jack, PlayerKind.bot, "evasive")  # still usable after the failed insert
    assert [p.name for p in r.players(Side.jack)] == ["random", "evasive"]


def test_registry_adds_and_gets_players(tmp_path):
    r = Registry(tmp_path / "league.sqlite")
    bot = r.addPlayer(Side.jack, PlayerKind.bot, "evasive")
    net = r.addPlayer("police", "network", "run-1", path="run-1/best.pt")
    child = r.addPlayer(Side.police, PlayerKind.network, "run-2", path="run-2/best.pt", parent=net.id, generation=3)
    assert r.player(bot.id) is bot and bot.side == Side.jack and bot.kind == PlayerKind.bot
    assert (bot.games, bot.active, bot.path, bot.parentId, bot.generation) == (0, True, None, None, None)
    assert (bot.rating, bot.weight) == (0.0, 0.0)
    assert net.side == Side.police and child.parentId == net.id and child.generation == 3
    assert bot.spec == "evasive" and child.spec == "run-2/best.pt"
    assert [p.id for p in r.players()] == [bot.id, net.id, child.id]
    assert [p.id for p in r.players(Side.police)] == [net.id, child.id]


def test_registry_add_match_adds_the_games_to_both_players(tmp_path):
    r = Registry(tmp_path / "league.sqlite")
    jack = r.addPlayer(Side.jack, PlayerKind.bot, "evasive")
    police = r.addPlayer(Side.police, PlayerKind.bot, "heuristic")
    other = r.addPlayer(Side.police, PlayerKind.bot, "random")
    assert r.matchCount() == 0 and not r.hasMatch(jack.id, police.id)
    r.addMatch(jack.id, police.id, games=10, jackWins=7, arrests=2, seed=123)
    r.addMatch(jack.id, police.id, games=4, jackWins=0, arrests=4, seed=124)
    assert r.matchCount() == 2 and r.hasMatch(jack.id, police.id) and not r.hasMatch(jack.id, other.id)
    assert [(m.jackId, m.policeId, m.games, m.jackWins, m.arrests, m.seed) for m in r.matches()] == [
        (jack.id, police.id, 10, 7, 2, 123),
        (jack.id, police.id, 4, 0, 4, 124),
    ]
    assert [m.seed for m in r.matches(after=r.matches()[0].id)] == [124]
    assert (r.player(jack.id).games, r.player(police.id).games, r.player(other.id).games) == (14, 14, 0)


def test_registry_open_generation_returns_the_unfinished_one_or_a_new_one(tmp_path):
    r = Registry(tmp_path / "league.sqlite")
    assert r.generations() == []
    first = r.openGeneration()
    assert r.openGeneration().id == first.id  # still unfinished: the same one
    assert first.finished is None and first.value is None
    r.finishGeneration(first.id, 0.42)
    second = r.openGeneration()
    assert second.id == first.id + 1
    assert [(g.id, g.value) for g in r.generations(finishedOnly=True)] == [(first.id, 0.42)]
    assert r.generations(finishedOnly=True)[0].finished is not None
    assert [g.id for g in r.generations()] == [first.id, second.id]


def test_registry_start_response_reuses_an_interrupted_response(tmp_path):
    r = Registry(tmp_path / "league.sqlite")
    parent = r.addPlayer(Side.jack, PlayerKind.network, "parent", path="parent.pt")
    generation = r.openGeneration()
    started = r.startResponse(generation.id, Side.jack, Role.main, None, "plain-jack.pt")
    again = r.startResponse(generation.id, Side.jack, Role.main, parent.id, "parent.pt")  # after a crash
    assert again.id == started.id and (again.parentId, again.init) == (parent.id, "parent.pt")
    police = r.startResponse(generation.id, Side.police, Role.main, None, "plain-police.pt")
    assert police.id != started.id
    assert [(b.side, b.init) for b in r.responses()] == [(Side.jack, "parent.pt"), (Side.police, "plain-police.pt")]
    assert [b.id for b in r.responses(Side.police)] == [police.id]
    assert r.response(generation.id, Side.jack).run is None and r.response(generation.id + 1, Side.jack) is None


def test_registry_keeps_one_response_per_generation_side_and_role(tmp_path):
    r = Registry(tmp_path / "league.sqlite")
    generation = r.openGeneration()
    main = r.startResponse(generation.id, Side.jack, Role.main, None, "plain-jack.pt")
    exploiter = r.startResponse(generation.id, Side.jack, Role.exploiter, None, "plain-jack.pt")
    assert exploiter.id != main.id and (main.role, exploiter.role) == (Role.main, Role.exploiter)
    assert r.response(generation.id, Side.jack).id == main.id  # the main by default
    assert r.response(generation.id, Side.jack, Role.exploiter).id == exploiter.id
    assert r.response(generation.id, Side.police, Role.exploiter) is None
    assert [b.id for b in r.responses(Side.jack, Role.exploiter)] == [exploiter.id]
    assert [b.id for b in r.responses(role=Role.main)] == [main.id]
    with pytest.raises(IntegrityError):  # the table itself allows only one
        r.session.add(BestResponse(generationId=generation.id, side=Side.jack, role=Role.main, init="x.pt"))
        r._commit()
    assert len(r.responses()) == 2


def test_registry_finish_response_records_the_run(tmp_path):
    r = Registry(tmp_path / "league.sqlite")
    generation = r.openGeneration()
    response = r.startResponse(generation.id, Side.police, Role.main, None, "plain-police.pt")
    assert response.trained is None
    r.finishResponse(response.id, "run-7", "run-7/best.pt", 0.61, 0.2)
    done = r.response(generation.id, Side.police)
    assert (done.run, done.path, done.trainRate, done.randomRate) == ("run-7", "run-7/best.pt", 0.61, 0.2)
    assert done.trained is not None and done.championId is None


def test_registry_add_champion_joins_the_population_and_records_it(tmp_path):
    r = Registry(tmp_path / "league.sqlite")
    parent = r.addPlayer(Side.jack, PlayerKind.network, "parent", path="parent.pt")
    generation = r.openGeneration()
    response = r.startResponse(generation.id, Side.jack, Role.exploiter, parent.id, "parent.pt")
    r.finishResponse(response.id, "run-1", "run-1/best.pt", 0.6, 0.1)
    champion = r.addChampion(r.response(generation.id, Side.jack, Role.exploiter))
    assert r.response(generation.id, Side.jack, Role.exploiter).championId == champion.id
    assert (champion.side, champion.kind, champion.name, champion.path) == (
        Side.jack,
        PlayerKind.network,
        "run-1",
        "run-1/best.pt",
    )
    assert (champion.parentId, champion.generation, champion.active) == (parent.id, generation.id, True)
    assert champion.role == Role.exploiter and parent.role is None  # added players (bots, imports): no role
    r.close()
    reopened = Registry(tmp_path / "league.sqlite")
    assert reopened.response(generation.id, Side.jack, Role.exploiter).championId == champion.id  # committed
    assert reopened.player(champion.id).role == Role.exploiter


def test_registry_latest_champion_is_the_roles_snapshot_from_the_most_recent_generation(tmp_path):
    r = Registry(tmp_path / "league.sqlite")
    assert r.latestChampion(Side.jack) is None
    first = addChampion(r, Side.jack, "jack-1")
    police = addChampion(r, Side.police, "police-2")
    second = addChampion(r, Side.jack, "jack-3")
    exploiter = addChampion(r, Side.jack, "jack-exploiter-4", role=Role.exploiter)
    assert r.latestChampion(Side.jack).id == second.id != first.id  # the main by default
    assert r.latestChampion(Side.jack, Role.main).id == second.id
    assert r.latestChampion(Side.jack, Role.exploiter).id == exploiter.id
    assert r.latestChampion(Side.police).id == police.id and r.latestChampion(Side.police, Role.exploiter) is None
    unfinished = r.openGeneration()
    r.startResponse(unfinished.id, Side.jack, Role.main, second.id, second.path)  # training, no snapshot yet
    assert r.latestChampion(Side.jack).id == second.id


def test_registry_exploiter_runs_are_the_lineage_since_the_last_start_from_scratch(tmp_path):
    r = Registry(tmp_path / "league.sqlite")
    assert r.exploiterRuns(Side.jack) == []
    first = addChampion(r, Side.jack, "x-1", role=Role.exploiter)  # from scratch
    assert [b.run for b in r.exploiterRuns(Side.jack)] == ["x-1"]
    addChampion(r, Side.jack, "x-2", role=Role.exploiter, parent=first)
    third = addChampion(r, Side.jack, "x-3", role=Role.exploiter)  # from scratch again
    addChampion(r, Side.jack, "main-4")  # mains and the other side don't count
    addChampion(r, Side.police, "police-x-5", role=Role.exploiter)
    fourth = addChampion(r, Side.jack, "x-6", role=Role.exploiter, parent=third)
    addChampion(r, Side.jack, "x-7", role=Role.exploiter, parent=fourth)
    unfinished = r.openGeneration()
    r.startResponse(unfinished.id, Side.jack, Role.exploiter, None, "plain-jack.pt")  # not joined: not a run yet
    assert [b.run for b in r.exploiterRuns(Side.jack)] == ["x-3", "x-6", "x-7"]  # oldest first
    assert [b.run for b in r.exploiterRuns(Side.police)] == ["police-x-5"]


def test_registry_best_is_the_top_rated_active_network_older_on_a_tie(tmp_path):
    r = Registry(tmp_path / "league.sqlite")
    assert r.best(Side.jack) is None
    bot = r.addPlayer(Side.jack, PlayerKind.bot, "evasive")
    a = r.addPlayer(Side.jack, PlayerKind.network, "a", path="a.pt")
    b = r.addPlayer(Side.jack, PlayerKind.network, "b", path="b.pt")
    top = r.addPlayer(Side.jack, PlayerKind.network, "top", path="top.pt")
    cop = r.addPlayer(Side.police, PlayerKind.network, "cop", path="cop.pt")
    r.setEquilibrium(
        Equilibrium(
            weights={Side.jack: {bot.id: 0.5, a.id: 0.2, b.id: 0.2, top.id: 0.1}, Side.police: {cop.id: 1.0}},
            ratings={Side.jack: {bot.id: 0.9, a.id: 0.4, b.id: 0.4, top.id: 0.6}, Side.police: {cop.id: 0.99}},
            value=0.5,
        )
    )
    assert r.best(Side.jack).id == top.id  # bots don't count
    assert r.best(Side.jack, kind=None).id == bot.id and r.best(Side.jack, kind=PlayerKind.bot).id == bot.id
    r.retire(top.id)
    assert r.best(Side.jack).id == a.id  # a tie: the older one


def test_registry_set_equilibrium_stores_every_rating_and_weight(tmp_path):
    r = Registry(tmp_path / "league.sqlite")
    jack = r.addPlayer(Side.jack, PlayerKind.bot, "evasive")
    police = r.addPlayer(Side.police, PlayerKind.bot, "heuristic")
    other = r.addPlayer(Side.police, PlayerKind.bot, "random")
    r.setEquilibrium(
        Equilibrium(
            weights={Side.jack: {jack.id: 1.0}, Side.police: {police.id: 0.25, other.id: 0.75}},
            ratings={Side.jack: {jack.id: 0.3}, Side.police: {police.id: 0.6, other.id: 0.7}},
            value=0.3,
        )
    )
    r.close()
    r = Registry(tmp_path / "league.sqlite")
    assert [(p.name, p.weight, p.rating) for p in r.players()] == [
        ("evasive", 1.0, 0.3),
        ("heuristic", 0.25, 0.6),
        ("random", 0.75, 0.7),
    ]


def test_registry_retire_takes_a_player_out_of_the_population(tmp_path):
    r = Registry(tmp_path / "league.sqlite")
    p = r.addPlayer(Side.police, PlayerKind.network, "old", path="old.pt")
    r.retire(p.id)
    assert not r.player(p.id).active and r.players(Side.police) == []
    assert [q.id for q in r.players(Side.police, activeOnly=False)] == [p.id]


def test_registry_flags(tmp_path):
    r = Registry(tmp_path / "league.sqlite")
    assert not r.flag("bootstrapped")
    r.setFlag("bootstrapped")
    r.setFlag("bootstrapped")  # setting it again is harmless
    assert r.flag("bootstrapped") and not r.flag("other")


def test_registry_persists_across_reopening(tmp_path):
    path = tmp_path / "sub" / "league.sqlite"
    r = Registry(path)
    jack = r.addPlayer(Side.jack, PlayerKind.network, "j", path="j.pt")
    police = r.addPlayer(Side.police, PlayerKind.bot, "random")
    r.addMatch(jack.id, police.id, 10, 6, 1, 7)
    r.retire(police.id)
    champion = addChampion(r, Side.jack, "run-1")
    unfinished = r.openGeneration()
    r.setFlag("bootstrapped")
    r.close()
    r = Registry(path)
    assert r.player(jack.id).games == 10 and not r.player(police.id).active and r.matchCount() == 1
    assert r.latestChampion(Side.jack).id == champion.id and r.flag("bootstrapped")
    assert [g.finished is None for g in r.generations()] == [False, True]
    assert r.openGeneration().id == unfinished.id


# ---------- 4. a main's opponent mix (mainMix) ----------

NO_SHARES = {"nashShare": 0.0, "mainShare": 0.0, "exploiterShare": 0.0, "uniformShare": 0.0}


def test_main_mix_gives_each_group_its_share():
    a, b, main, exploiter = opponents = transientPlayers(Side.police, 4, firstId=1)
    nash = {a.id: 0.75, b.id: 0.25, main.id: 0.0, exploiter.id: 0.0}
    weights = mainMix(opponents, nash, main, exploiter, LeagueConfig())  # Nash 0.4, main, exploiter, everyone 0.2
    assert weights == pytest.approx(
        {a.id: 0.4 * 0.75 + 0.2 / 4, b.id: 0.4 * 0.25 + 0.2 / 4, main.id: 0.2 + 0.2 / 4, exploiter.id: 0.2 + 0.2 / 4}
    )
    assert sum(weights.values()) == pytest.approx(1.0)


def test_main_mix_gives_an_empty_groups_share_to_the_others():
    a, b, main = opponents = transientPlayers(Side.police, 3, firstId=1)
    nash = {a.id: 1.0, b.id: 0.0, main.id: 0.0}
    noExploiter = mainMix(opponents, nash, main, None, LeagueConfig())  # 0.4 + 0.2 + 0.2 of 0.8
    assert noExploiter == pytest.approx(
        {a.id: (0.4 + 0.2 / 3) / 0.8, b.id: (0.2 / 3) / 0.8, main.id: (0.2 + 0.2 / 3) / 0.8}
    )
    nobody = mainMix(opponents, nash, None, None, LeagueConfig())  # 0.4 + 0.2 of 0.6
    assert nobody == pytest.approx({a.id: (0.4 + 0.2 / 3) / 0.6, b.id: (0.2 / 3) / 0.6, main.id: (0.2 / 3) / 0.6})
    assert sum(noExploiter.values()) == pytest.approx(1.0) and sum(nobody.values()) == pytest.approx(1.0)


def test_main_mix_leaves_out_a_group_without_a_share():
    a, main, exploiter = opponents = transientPlayers(Side.jack, 3, firstId=1)
    nash = {a.id: 1.0, main.id: 0.0, exploiter.id: 0.0}
    onlyTheMain = mainMix(opponents, nash, main, exploiter, LeagueConfig(**{**NO_SHARES, "mainShare": 0.3}))
    assert onlyTheMain == pytest.approx({a.id: 0.0, main.id: 1.0, exploiter.id: 0.0})
    onlyNash = mainMix(opponents, nash, main, exploiter, LeagueConfig(**{**NO_SHARES, "nashShare": 2.0}))
    assert onlyNash == pytest.approx(nash)


@pytest.mark.parametrize("seed", range(6))
def test_main_mix_weights_are_a_distribution_over_the_opponents(seed):
    rng = np.random.default_rng(seed)
    opponents = transientPlayers(Side.jack, int(rng.integers(1, 8)), firstId=1)
    nash = dict(zip((o.id for o in opponents), rng.dirichlet(np.ones(len(opponents))), strict=False))
    shares = rng.random(4) * (rng.random(4) < 0.7)  # some shares zero
    shares[0] += 0.01  # the Nash group always has somebody in it
    main = opponents[int(rng.integers(len(opponents)))]
    exploiter = opponents[int(rng.integers(len(opponents)))] if rng.random() < 0.5 else None
    config = LeagueConfig(nashShare=shares[0], mainShare=shares[1], exploiterShare=shares[2], uniformShare=shares[3])
    weights = mainMix(opponents, nash, main, exploiter, config)
    assert set(weights) == {o.id for o in opponents}
    assert all(w >= 0 for w in weights.values()) and sum(weights.values()) == pytest.approx(1.0)


def test_main_mix_gives_copies_of_a_weak_player_no_nash_share_but_the_uniform_share():
    table = metaGameOf(PENNIES_TABLE + [[0.1, 0.1], [0.1, 0.1]])  # a weak Jack and its copy
    evasive, wander, weak, copy = table.jacks
    nash = table.solve().weights[Side.jack]
    weights = mainMix(table.jacks, nash, None, None, LeagueConfig())  # Nash 0.4, everyone 0.2, of 0.6
    assert weights[weak.id] == pytest.approx((0.2 / 4) / 0.6) and weights[copy.id] == pytest.approx(weights[weak.id])
    assert weights[evasive.id] == pytest.approx((0.4 * 0.4 + 0.2 / 4) / 0.6)
    assert weights[wander.id] == pytest.approx((0.4 * 0.6 + 0.2 / 4) / 0.6)
    # a player missing from the Nash mix counts as weight 0 there
    assert mainMix(table.jacks, {evasive.id: 0.4, wander.id: 0.6}, None, None, LeagueConfig()) == pytest.approx(weights)


def test_main_mix_needs_a_positive_share_with_somebody_in_it():
    a, b = opponents = transientPlayers(Side.police, 2, firstId=1)
    nash = {a.id: 0.5, b.id: 0.5}
    with pytest.raises(ValueError, match="positive share"):
        mainMix(opponents, nash, a, b, LeagueConfig(**NO_SHARES))
    with pytest.raises(ValueError, match="positive share"):  # shares only on groups with nobody in them
        mainMix(opponents, nash, None, None, LeagueConfig(**{**NO_SHARES, "mainShare": 0.5, "exploiterShare": 0.5}))
    with pytest.raises(ValueError, match="positive share"):
        mainMix([], {}, None, None, LeagueConfig())


# ---------- 5. bootstrap ----------


def test_bootstrap_adds_every_bot_of_both_sides(tmp_path, monkeypatch):
    lg = newLeague(tmp_path, monkeypatch)
    lg.bootstrap()
    r = lg.registry
    for side in Side:
        assert [p.name for p in r.players(side)] == names(side)
        assert all(p.kind == PlayerKind.bot and p.path is None for p in r.players(side))
    assert r.flag("bootstrapped")


def test_bootstrap_plays_every_pair_once_and_solves(tmp_path, monkeypatch):
    lg = newLeague(tmp_path, monkeypatch, evalGames=10)
    lg.bootstrap()
    r = lg.registry
    jacks, police = r.players(Side.jack), r.players(Side.police)
    assert len(lg.play.calls) == r.matchCount() == len(jacks) * len(police) == 8
    assert sorted(lg.play.calls) == sorted((j.spec, p.spec) for j in jacks for p in police)
    assert len({m.seed for m in r.matches()}) == r.matchCount()  # every pairing its own games
    assert all(j.games == 10 * len(police) for j in jacks) and all(p.games == 10 * len(jacks) for p in police)
    # the pennies equilibrium, stored as weights and ratings
    assert weightsNow(r, Side.jack) == pytest.approx(
        {"evasive": 0.4, "random": 0.0, "shortest_path": 0.0, "wander": 0.6}
    )
    assert weightsNow(r, Side.police) == pytest.approx({"heuristic": 0.7, "random": 0.3})
    assert {p.name: p.rating for p in jacks} == pytest.approx(
        {"evasive": 0.48, "random": 0.0, "shortest_path": 0.0, "wander": 0.48}
    )
    assert {p.name: p.rating for p in police} == pytest.approx({"heuristic": 0.52, "random": 0.52})


def test_bootstrap_adds_imports_with_their_side_name_and_portable_path(tmp_path, monkeypatch):
    jackImport = saveCheckpoint(tmp_path / "seeds" / "jack-run-a" / "best.pt", Side.jack)
    policeImport = saveCheckpoint(tmp_path / "seeds" / "police-seed.pt", Side.police)
    lg = newLeague(tmp_path, monkeypatch, imports=[str(jackImport), str(policeImport)])
    lg.bootstrap()
    r = lg.registry
    [jack] = networks(r, Side.jack)
    [police] = networks(r, Side.police)
    assert (jack.name, jack.path, jack.generation) == ("import-jack-run-a", portable(jackImport), None)
    assert (police.name, police.path, police.generation) == ("import-police-seed", portable(policeImport), None)
    assert r.hasMatch(jack.id, police.id) and r.matchCount() == 5 * 3
    assert (str(jackImport), str(policeImport)) in lg.play.calls


def test_an_imports_name_is_its_run_folder_or_its_file_name():
    assert League._importName(SERVER / "training" / "checkpoints" / "run-x" / "best.pt") == "import-run-x"
    assert League._importName(Path("runs/run-y/last.pt")) == "import-run-y"
    assert League._importName(Path("seeds/strong.pt")) == "import-strong"


def test_bootstrap_twice_does_nothing(tmp_path, monkeypatch):
    lg = newLeague(tmp_path, monkeypatch)
    lg.bootstrap()
    before = [(p.id, p.name, p.rating, p.weight, p.games) for p in lg.registry.players(activeOnly=False)]
    lg.bootstrap()
    lg.registry.close()
    again = newLeague(tmp_path, monkeypatch, play=lg.play)
    again.bootstrap()
    after = [(p.id, p.name, p.rating, p.weight, p.games) for p in again.registry.players(activeOnly=False)]
    assert after == before and again.registry.matchCount() == len(lg.play.calls) == 8


def test_bootstrap_resumes_after_a_crashed_match(tmp_path, monkeypatch):
    crashing = FakeMatches(penniesScore, failAt=lambda jack, police, played: played == 5)
    lg = newLeague(tmp_path, monkeypatch, play=crashing)
    with pytest.raises(RuntimeError, match="match crashed"):
        lg.bootstrap()
    assert lg.registry.matchCount() == 5 and not lg.registry.flag("bootstrapped")
    lg.registry.close()

    lg = newLeague(tmp_path, monkeypatch)
    lg.bootstrap()
    r = lg.registry
    assert len(lg.play.calls) == 3  # only the pairs that hadn't met
    assert r.matchCount() == 8 and len(r.players(activeOnly=False)) == 6  # no bot added twice
    assert r.flag("bootstrapped")


def test_imports_of_another_network_shape_play_alongside_the_plain_networks(tmp_path, monkeypatch):
    twoLayers = saveCheckpoint(tmp_path / "seeds" / "old-jack" / "best.pt", Side.jack, hidden=8, layers=2)
    lg = newLeague(tmp_path, monkeypatch, imports=[str(twoLayers)], network=NetworkSpec(hidden=8, layers=3))
    lg.run(generations=1)
    r = lg.registry
    imported = next(p for p in networks(r, Side.jack) if p.name == "import-old-jack")
    policeMain = r.latestChampion(Side.police)
    assert torch.load(imported.path)["layers"] == 2
    assert torch.load(policeMain.path)["layers"] == 3  # a copy of the plain police network
    assert r.hasMatch(imported.id, policeMain.id)
    # the league's matches were scripted: one real game between the two shapes
    result = playRealMatch(make(Side.jack, imported.spec), make(Side.police, policeMain.spec), games=1, seed=3)
    assert result.games == 1


# ---------- 6. a generation ----------


def test_a_generation_trains_both_mains_then_both_exploiters_jack_first(tmp_path, monkeypatch):
    lg = newLeague(tmp_path, monkeypatch, name="order")
    lg.run(generations=1)
    calls = lg.fakeTrainer.calls
    assert [(c.generation, c.side, c.role) for c in calls] == [
        (1, Side.jack, Role.main),
        (1, Side.police, Role.main),
        (1, Side.jack, Role.exploiter),
        (1, Side.police, Role.exploiter),
    ]
    assert [c.mix.side for c in calls] == [Side.police, Side.jack, Side.police, Side.jack]
    assert [c.runPrefix for c in calls] == ["league-order-g1"] * 2 + ["league-order-g1-exploiter"] * 2


def test_without_exploiters_a_generation_trains_only_the_mains(tmp_path, monkeypatch):
    lg = newLeague(tmp_path, monkeypatch, exploiters=False)
    lg.run(generations=2)
    r = lg.registry
    assert [(c.generation, c.side, c.role) for c in lg.fakeTrainer.calls] == [
        (1, Side.jack, Role.main),
        (1, Side.police, Role.main),
        (2, Side.jack, Role.main),
        (2, Side.police, Role.main),
    ]
    assert r.responses(role=Role.exploiter) == []
    assert {p.role for side in Side for p in networks(r, side)} == {Role.main}
    assert all(r.latestChampion(side, Role.exploiter) is None for side in Side)


def test_with_only_the_nash_share_a_main_trains_against_the_other_sides_equilibrium_mix(tmp_path, monkeypatch):
    lg = newLeague(tmp_path, monkeypatch, **{**NO_SHARES, "nashShare": 1.0})
    lg.run(generations=1)
    jackCall, policeCall = callsOf(lg.fakeTrainer, Role.main)
    # the pennies equilibrium of the bots; the Jacks without weight are left out
    assert [specOf(m) for m in jackCall.mix.members] == ["heuristic", "random"]
    assert jackCall.mix.weights == pytest.approx([0.7, 0.3])
    assert [specOf(m) for m in policeCall.mix.members] == ["evasive", "wander"]
    assert policeCall.mix.weights == pytest.approx([0.4, 0.6])
    assert any("against heuristic 70%, random 30%" in line for line in lg.lines)


def test_in_the_first_generation_a_mains_mix_is_its_nash_and_uniform_shares(tmp_path, monkeypatch):
    """No main or exploiter has joined yet: their shares go to the others (Nash 0.4 and everyone 0.2, of 0.6)."""
    lg = newLeague(tmp_path, monkeypatch)
    lg.run(generations=1)
    jackCall, policeCall = callsOf(lg.fakeTrainer, Role.main)
    assert mixOf(jackCall) == pytest.approx(
        {"heuristic": (0.4 * 0.7 + 0.2 / 2) / 0.6, "random": (0.4 * 0.3 + 0.2 / 2) / 0.6}
    )
    assert mixOf(policeCall) == pytest.approx(
        {
            "evasive": (0.4 * 0.4 + 0.2 / 4) / 0.6,
            "wander": (0.4 * 0.6 + 0.2 / 4) / 0.6,
            "random": (0.2 / 4) / 0.6,
            "shortest_path": (0.2 / 4) / 0.6,
        }
    )
    assert any("against heuristic 63%, random 37%" in line for line in lg.lines)


def test_a_mains_nash_share_is_the_equilibrium_from_the_start_of_the_generation(tmp_path, monkeypatch):
    """The police main trains against the same Jack mix as before Jack's main
    trained; in every generation the mix holds exactly the opponents with weight."""
    lg = newLeague(
        tmp_path, monkeypatch, score=byStrength(laterChampionsAreStronger), **{**NO_SHARES, "nashShare": 1.0}
    )
    lg.bootstrap()
    for generation in (1, 2, 3):
        startWeights = {side: weightsNow(lg.registry, side) for side in Side}
        lg.run(generations=1)
        for call in callsOf(lg.fakeTrainer, Role.main)[-2:]:
            expected = {spec: w for spec, w in startWeights[call.side.opponent].items() if w > MIN_WEIGHT}
            assert call.generation == generation
            assert mixOf(call) == pytest.approx(expected)


@pytest.mark.parametrize("exploiters", [True, False])
def test_a_mains_mix_puts_the_main_and_exploiter_shares_on_the_other_sides_previous_snapshots(
    tmp_path, monkeypatch, exploiters
):
    lg = newLeague(tmp_path, monkeypatch, score=byStrength(laterChampionsAreStronger), exploiters=exploiters)
    lg.run(generations=1)
    r = lg.registry
    start = {side: weightsNow(r, side) for side in Side}
    previous = {side: (r.latestChampion(side, Role.main), r.latestChampion(side, Role.exploiter)) for side in Side}
    lg.run(generations=1)
    for call in callsOf(lg.fakeTrainer, Role.main)[-2:]:
        nash, (main, exploiter) = start[call.side.opponent], previous[call.side.opponent]
        assert call.generation == 2 and main.generation == 1  # not the main that trained just before
        expected = {spec: 0.4 * w + 0.2 / len(nash) for spec, w in nash.items()}
        expected[main.spec] += 0.2
        if exploiters:
            expected[exploiter.spec] += 0.2
        total = 1.0 if exploiters else 0.8  # without an exploiter its share goes to the others
        assert mixOf(call) == pytest.approx({spec: w / total for spec, w in expected.items()})


def test_the_first_generation_starts_from_plain_networks_of_the_configured_shape(tmp_path, monkeypatch):
    lg = newLeague(tmp_path, monkeypatch, network=NetworkSpec(hidden=8, layers=1))
    lg.run(generations=1)
    r = lg.registry
    assert len(lg.fakeTrainer.calls) == 4
    for call in lg.fakeTrainer.calls:  # the mains and the exploiters
        plain = tmp_path / "league" / f"plain-{call.side.value}.pt"
        assert call.args.init == portable(plain)
        checkpoint = torch.load(plain)
        assert (checkpoint["side"], checkpoint["net"], checkpoint["hidden"], checkpoint["layers"]) == (
            call.side.value,
            "gnn",
            8,
            1,
        )
        response = r.response(1, call.side, call.role)
        assert (response.parentId, response.init) == (None, portable(plain))
        assert r.player(response.championId).parentId is None
    assert all(p.kind == PlayerKind.bot for p in r.players(activeOnly=False) if p.generation is None)


def test_the_plain_networks_are_whatever_kind_the_spec_names(tmp_path, monkeypatch):
    lg = newLeague(tmp_path, monkeypatch, network=NetworkSpec("gat", hidden=8, layers=1))
    lg.run(generations=1)
    for side in Side:
        checkpoint = torch.load(tmp_path / "league" / f"plain-{side.value}.pt")
        assert (checkpoint["net"], checkpoint["hidden"], checkpoint["layers"]) == ("gat", 8, 1)


def test_later_generations_mains_continue_from_the_sides_latest_main(tmp_path, monkeypatch):
    lg = newLeague(tmp_path, monkeypatch)
    lg.run(generations=3)
    r = lg.registry
    for call in callsOf(lg.fakeTrainer, Role.main)[2:]:
        previous = r.player(r.response(call.generation - 1, call.side, Role.main).championId)
        assert previous.role == Role.main
        assert call.args.init == previous.path
        response = r.response(call.generation, call.side, Role.main)
        assert (response.parentId, response.init) == (previous.id, previous.path)
        assert r.player(response.championId).parentId == previous.id


@pytest.mark.parametrize("side", list(Side))
def test_a_start_checkpoint_is_where_that_sides_main_starts_in_the_first_generation_only(tmp_path, monkeypatch, side):
    start = saveCheckpoint(tmp_path / "seeds" / f"start-{side.value}" / "best.pt", side, hidden=8, layers=2)
    option = "startJack" if side == Side.jack else "startPolice"
    lg = newLeague(tmp_path, monkeypatch, network=NetworkSpec(hidden=8, layers=3), **{option: str(start)})
    lg.run(generations=2)
    r = lg.registry
    plain = {s: portable(tmp_path / "league" / f"plain-{s.value}.pt") for s in Side}
    first = r.response(1, side, Role.main)
    assert (first.init, first.parentId) == (portable(start), None)
    firstMain = r.player(first.championId)
    assert torch.load(firstMain.path)["layers"] == 2  # the fake run copies its start
    second = r.response(2, side, Role.main)
    assert (second.init, second.parentId) == (firstMain.path, firstMain.id)  # then the main's own lineage
    assert r.response(1, side.opponent, Role.main).init == plain[side.opponent]  # the other side: plain
    assert r.response(1, side, Role.exploiter).init == plain[side]  # an exploiter starts from scratch
    assert all(p.path != portable(start) for p in r.players(activeOnly=False))  # the start isn't a player


def test_the_trainer_gets_the_league_training_args(tmp_path, monkeypatch):
    lg = newLeague(tmp_path, monkeypatch, name="args", budget=3000, epoch=5000, envs=3, trainEval=4, seed=40)
    lg.run(generations=2)
    # seed + 4 * generation, + 1 for the police, + 2 for an exploiter
    seeds = {
        (1, Side.jack, Role.main): 44,
        (1, Side.police, Role.main): 45,
        (1, Side.jack, Role.exploiter): 46,
        (1, Side.police, Role.exploiter): 47,
        (2, Side.jack, Role.main): 48,
        (2, Side.police, Role.main): 49,
        (2, Side.jack, Role.exploiter): 50,
        (2, Side.police, Role.exploiter): 51,
    }
    calls = lg.fakeTrainer.calls
    assert len(calls) == 8
    for call in calls:
        a = call.args
        assert a.side == call.side.value and a.episode == "game"
        assert a.opponent == ("league-mix" if call.role == Role.main else "main")
        assert a.full_budget  # a run trains for the whole budget
        assert a.decisions == 3000 and a.epoch == 3000  # min(epoch, budget)
        assert a.envs == 3 and a.eval_episodes == 4
        assert a.seed == seeds[(call.generation, call.side, call.role)]
        assert a.init == lg.registry.response(call.generation, call.side, call.role).init
        assert call.runPrefix == f"league-args-g{call.generation}" + (
            "-exploiter" if call.role == Role.exploiter else ""
        )
    lg = newLeague(tmp_path / "small-epoch", monkeypatch, budget=3000, epoch=1000)
    lg.run(generations=1)
    assert lg.fakeTrainer.calls[0].args.epoch == 1000


def test_an_exploiter_trains_only_against_the_other_sides_new_main(tmp_path, monkeypatch):
    lg = newLeague(tmp_path, monkeypatch, score=byStrength(laterChampionsAreStronger))
    lg.run(generations=3)
    r = lg.registry
    exploiterCalls = callsOf(lg.fakeTrainer, Role.exploiter)
    assert [(c.generation, c.side) for c in exploiterCalls] == [(g, side) for g in (1, 2, 3) for side in Side]
    for call in exploiterCalls:
        target = r.player(r.response(call.generation, call.side.opponent, Role.main).championId)
        assert target.generation == call.generation  # the main that trained in this generation
        assert call.mix.side == call.side.opponent
        assert mixOf(call) == pytest.approx({target.spec: 1.0})
        assert any(
            f"{call.side.value} exploiter" in line and f"against {target.name} 100%" in line for line in lg.lines
        )


def exploiterParents(registry: Registry, side: Side) -> list[int | None]:
    """Per generation, the generation of the snapshot the side's exploiter
    continued from (None: from scratch)."""
    return [
        registry.player(b.parentId).generation if b.parentId else None for b in registry.responses(side, Role.exploiter)
    ]


def test_an_exploiter_starts_from_scratch_after_exploiter_span_runs(tmp_path, monkeypatch):
    lg = newLeague(tmp_path, monkeypatch, exploiterSpan=2)  # rate 0.5: never reaches the target
    lg.run(generations=5)
    r = lg.registry
    for side in Side:
        assert exploiterParents(r, side) == [None, 1, None, 3, None]
        plain = portable(tmp_path / "league" / f"plain-{side.value}.pt")
        for run in r.responses(side, Role.exploiter):
            parent = r.player(run.parentId) if run.parentId else None
            assert run.init == (parent.path if parent else plain)
            assert parent is None or parent.role == Role.exploiter
        assert [b.generationId for b in r.exploiterRuns(side)] == [5]
        assert [b.parentId for b in r.responses(side, Role.main)][1:] == [
            b.championId for b in r.responses(side, Role.main)
        ][:-1]  # the mains never restart


def ratesByRole(main: float, exploiter: Callable[[int], float]) -> Callable[[int, Side, Role], float]:
    """A FakeTrainer rate: every main's `main`, an exploiter's by generation."""

    def rate(generation: int, side: Side, role: Role) -> float:
        return main if role == Role.main else exploiter(generation)

    return rate


def test_an_exploiter_starts_from_scratch_once_its_last_run_reached_the_target(tmp_path, monkeypatch):
    rates = {1: 0.7, 2: 0.69, 3: 0.9, 4: 0.1}  # the target is 0.7: reached in generations 1 and 3
    trainer = FakeTrainer(tmp_path / "runs", rate=ratesByRole(0.95, rates.get))
    lg = newLeague(tmp_path, monkeypatch, trainer=trainer)
    lg.run(generations=4)
    r = lg.registry
    for side in Side:
        assert exploiterParents(r, side) == [None, None, 2, None]
        assert [b.trainRate for b in r.responses(side, Role.exploiter)] == [0.7, 0.69, 0.9, 0.1]
        assert [b.parentId is None for b in r.responses(side, Role.main)] == [True, False, False, False]


def test_both_mains_and_both_exploiters_join_with_their_role_and_play_every_opponent(tmp_path, monkeypatch):
    lg = newLeague(tmp_path, monkeypatch, name="join", evalGames=6)
    lg.bootstrap()
    r = lg.registry
    before = {(m.jackId, m.policeId) for m in r.matches()}
    seen = r.matches()[-1].id
    lg.run(generations=1)
    snapshots = {(p.side, p.role): p for p in champions(r, 1)}
    assert len(champions(r, 1)) == 4 and set(snapshots) == {(side, role) for side in Side for role in Role}
    for (side, role), snapshot in snapshots.items():
        suffix = "-exploiter" if role == Role.exploiter else ""
        assert (snapshot.kind, snapshot.name) == (PlayerKind.network, f"league-join-g1{suffix}-{side.value}")
        assert snapshot.path == portable(tmp_path / "runs" / snapshot.name / "last.pt")  # the end of the run
        assert r.response(1, side, role).championId == snapshot.id
        assert snapshot.games == 6 * len(r.players(side.opponent))
        assert f"generation 1: {side.value} {role.value} {snapshot.name} joins" in lg.lines
    assert all(p.role is None for p in r.players() if p.kind == PlayerKind.bot)
    new = [(m.jackId, m.policeId) for m in r.matches(after=seen)]
    allPairs = {(j.id, p.id) for j in r.players(Side.jack) for p in r.players(Side.police)}
    assert sorted(new) == sorted(allPairs - before)  # every new pair once, the snapshots' own matches too
    assert all(m.games == 6 for m in r.matches(after=seen))


def test_a_generation_stores_ratings_weights_and_its_value(tmp_path, monkeypatch):
    lg = newLeague(
        tmp_path,
        monkeypatch,
        score=byStrength(laterChampionsAreStronger),
        trainer=FakeTrainer(tmp_path / "runs", rate=0.75, randomRate=0.25),
    )
    lg.run(generations=2)
    r = lg.registry
    equilibrium = solveNow(r)
    for side in Side:
        for p in r.players(side):
            assert p.rating == pytest.approx(equilibrium.ratings[side][p.id])
            assert p.weight == pytest.approx(equilibrium.weights[side][p.id])
        assert sum(p.weight for p in r.players(side)) == pytest.approx(1.0)
    generations = r.generations()
    assert [g.id for g in generations] == [1, 2] and all(g.finished is not None for g in generations)
    assert generations[-1].value == pytest.approx(equilibrium.value)
    assert len(r.responses()) == 8 and all((b.trainRate, b.randomRate) == (0.75, 0.25) for b in r.responses())
    assert any("generation 2 done: Jack's equilibrium win rate" in line for line in lg.lines)


# ---------- 7. resume ----------


def test_resume_after_a_crash_in_the_police_mains_training_trains_only_what_is_left(tmp_path, monkeypatch):
    trainer = FakeTrainer(tmp_path / "runs", failOnce={(1, Side.police, Role.main)})
    lg = newLeague(tmp_path, monkeypatch, trainer=trainer)
    with pytest.raises(RuntimeError, match="training crashed"):
        lg.run(generations=1)
    r = lg.registry
    assert r.response(1, Side.jack).run is not None and r.response(1, Side.police).run is None
    assert networks(r, Side.jack) == [] and r.generations()[0].finished is None  # nobody joined yet
    assert r.responses(role=Role.exploiter) == []
    jackRun = r.response(1, Side.jack).run
    r.close()

    lg = newLeague(tmp_path, monkeypatch, trainer=trainer)
    lg.run(generations=1)
    r = lg.registry
    assert [(c.generation, c.side, c.role) for c in trainer.calls] == [
        (1, Side.jack, Role.main),
        (1, Side.police, Role.main),
        (1, Side.police, Role.main),
        (1, Side.jack, Role.exploiter),
        (1, Side.police, Role.exploiter),
    ]
    crashed, resumed = trainer.calls[1], trainer.calls[2]
    assert [specOf(m) for m in resumed.mix.members] == [specOf(m) for m in crashed.mix.members]
    assert resumed.mix.weights == pytest.approx(crashed.mix.weights)
    assert [g.id for g in r.generations()] == [1] and r.generations()[0].finished is not None
    assert len(r.responses()) == 4 and r.response(1, Side.jack).run == jackRun
    assert sorted(p.name for p in champions(r, 1)) == [
        "league-test-g1-exploiter-jack",
        "league-test-g1-exploiter-police",
        "league-test-g1-jack",
        "league-test-g1-police",
    ]
    assert not any("bootstrap" in line for line in lg.lines)


def test_resume_after_a_crash_in_an_exploiters_training_trains_only_that_exploiter(tmp_path, monkeypatch):
    trainer = FakeTrainer(tmp_path / "runs", failOnce={(1, Side.police, Role.exploiter)})
    lg = newLeague(tmp_path, monkeypatch, trainer=trainer)
    with pytest.raises(RuntimeError, match="training crashed"):
        lg.run(generations=1)
    r = lg.registry
    mains = {(p.side, p.role): p.id for p in champions(r, 1)}
    assert set(mains) == {(Side.jack, Role.main), (Side.police, Role.main)}  # the mains joined
    jackExploiter = r.response(1, Side.jack, Role.exploiter)
    assert jackExploiter.run is not None and jackExploiter.championId is None  # trained, not joined yet
    assert r.response(1, Side.police, Role.exploiter).run is None and r.generations()[0].finished is None
    r.close()

    lg = newLeague(tmp_path, monkeypatch, trainer=trainer)
    lg.run(generations=1)
    r = lg.registry
    assert [(c.generation, c.side, c.role) for c in trainer.calls[4:]] == [(1, Side.police, Role.exploiter)]
    crashed, resumed = trainer.calls[3], trainer.calls[4]
    jackMain = r.player(mains[(Side.jack, Role.main)])
    assert mixOf(resumed) == mixOf(crashed) == pytest.approx({jackMain.spec: 1.0})
    assert len(r.responses()) == 4 and len(champions(r, 1)) == 4  # no duplicate snapshots
    assert {(p.side, p.role): p.id for p in champions(r, 1) if p.role == Role.main} == mains
    assert r.response(1, Side.jack, Role.exploiter).run == jackExploiter.run
    assert [g.id for g in r.generations()] == [1] and r.generations()[0].finished is not None


def test_resume_after_a_crash_in_the_matches_plays_only_the_missing_pairs(tmp_path, monkeypatch):
    crashing = FakeMatches(
        penniesScore, failAt=lambda jack, police, played: generationOf(jack) == 1 and police == "random"
    )
    lg = newLeague(tmp_path, monkeypatch, play=crashing)
    with pytest.raises(RuntimeError, match="match crashed"):
        lg.run(generations=1)
    r = lg.registry
    assert len(champions(r, 1)) == 4 and r.generations()[0].finished is None
    played = {(m.jackId, m.policeId) for m in r.matches()}
    r.close()

    lg = newLeague(tmp_path, monkeypatch, trainer=lg.fakeTrainer)
    lg.run(generations=1)
    r = lg.registry
    allPairs = {(j.id, p.id) for j in r.players(Side.jack) for p in r.players(Side.police)}
    assert len(lg.play.calls) == len(allPairs - played)  # only the missing pairs
    assert r.matchCount() == len(allPairs)
    assert len(champions(r, 1)) == 4 and len(lg.fakeTrainer.calls) == 4  # no retraining, no duplicates
    assert [g.id for g in r.generations()] == [1] and r.generations()[0].finished is not None


# ---------- 8. pruning ----------


def startMixes(r: Registry, mixes: list[dict[int, float]]) -> Generation:
    """A generation per mix, each starting from it (weights by player id); the
    last one is left open: it's the generation that prunes."""
    for k, mix in enumerate(mixes):
        generation = r.openGeneration()
        r.recordStartMix(generation.id, mix)
        if k < len(mixes) - 1:
            r.finishGeneration(generation.id, 0.5)
    return generation


def test_pruning_lets_a_side_exceed_max_networks_only_by_networks_not_yet_settled_out(tmp_path, monkeypatch):
    lg = newLeague(tmp_path, monkeypatch, score=byStrength(laterChampionsAreStronger), maxNetworks=3, pruneAfter=2)
    counts = []
    for _generation in range(1, 8):
        lg.run(generations=1)
        r = lg.registry
        counts.append(len(networks(r, Side.jack)))
        for side in Side:
            active = [p.id for p in networks(r, side)]
            assert r.latestChampion(side, Role.main).id in active
            assert r.latestChampion(side, Role.exploiter).id in active
            assert [p.name for p in r.players(side) if p.kind == PlayerKind.bot] == names(side)
    # the three kept, plus the last generation's main and exploiter, outside the mix for one generation only
    assert counts == [2, 4, 5, 5, 5, 5, 5]
    assert all(len(networks(lg.registry, side, activeOnly=False)) == 14 for side in Side)


def test_pruning_drops_only_networks_settled_outside_the_mix_lowest_rated_first(tmp_path, monkeypatch):
    lg = newLeague(tmp_path, monkeypatch, maxNetworks=2, pruneAfter=3)
    r = lg.registry
    latest = addChampion(r, Side.jack, "latest")
    bot = r.addPlayer(Side.jack, PlayerKind.bot, "evasive")
    inLow = r.addPlayer(Side.jack, PlayerKind.network, "in-low", path="in-low.pt")
    inHigh = r.addPlayer(Side.jack, PlayerKind.network, "in-high", path="in-high.pt")
    outHigh = r.addPlayer(Side.jack, PlayerKind.network, "out-high", path="out-high.pt")
    outLow = r.addPlayer(Side.jack, PlayerKind.network, "out-low", path="out-low.pt")
    lately = r.addPlayer(Side.jack, PlayerKind.network, "lately-in", path="lately-in.pt")
    newcomer = r.addPlayer(Side.jack, PlayerKind.network, "newcomer", path="newcomer.pt")
    old = {bot.id: 0.5, inLow.id: 0.3, inHigh.id: 0.2, outHigh.id: 0.0, outLow.id: 0.0, latest.id: 0.0}
    generation = startMixes(
        r,
        [
            {**old, lately.id: 0.0},
            {**old, lately.id: 0.1},  # in the mix two generations ago
            {**old, lately.id: 0.0, newcomer.id: 0.0},
        ],
    )  # out, but only for one generation
    everyone = [bot, inLow, inHigh, outHigh, outLow, lately, newcomer, latest]
    weights = {**old, lately.id: 0.0, newcomer.id: MIN_WEIGHT / 2}
    ratings = {
        bot.id: 0.05,
        inLow.id: 0.2,
        inHigh.id: 0.6,
        outHigh.id: 0.9,
        outLow.id: 0.1,
        lately.id: 0.0,
        newcomer.id: 0.0,
        latest.id: 0.0,
    }
    equilibrium = Equilibrium(
        weights={Side.jack: weights, Side.police: {}}, ratings={Side.jack: ratings, Side.police: {}}, value=0.5
    )
    assert set(weights) == {p.id for p in everyone}
    lg._prune(Side.jack, equilibrium, generation)
    assert [p.name for p in networks(r, Side.jack)] == ["latest", "in-low", "in-high", "lately-in", "newcomer"]
    assert r.player(bot.id).active  # bots are never pruned
    retired = [line for line in lg.lines if "pruned" in line]
    assert [line.split()[1] for line in retired] == ["out-low", "out-high"]  # lowest rated first


def test_pruning_never_drops_the_latest_main_or_the_current_exploiter(tmp_path, monkeypatch):
    lg = newLeague(tmp_path, monkeypatch, maxNetworks=0, pruneAfter=1)
    r = lg.registry
    oldMain = addChampion(r, Side.jack, "main-1")
    oldExploiter = addChampion(r, Side.jack, "exploiter-2", role=Role.exploiter)
    main = addChampion(r, Side.jack, "main-3", parent=oldMain)
    exploiter = addChampion(r, Side.jack, "exploiter-4", role=Role.exploiter)  # restarted from scratch
    policeExploiter = addChampion(r, Side.police, "police-exploiter-5", role=Role.exploiter)
    # all four settled outside the mix, the protected two rated lowest: they'd go first
    outside = {p.id: 0.0 for p in (oldMain, oldExploiter, main, exploiter)}
    generation = startMixes(r, [{**outside, policeExploiter.id: 1.0}])
    equilibrium = Equilibrium(
        weights={Side.jack: outside, Side.police: {policeExploiter.id: 1.0}},
        ratings={
            Side.jack: {oldMain.id: 0.9, oldExploiter.id: 0.8, main.id: 0.0, exploiter.id: 0.0},
            Side.police: {policeExploiter.id: 0.5},
        },
        value=0.5,
    )
    lg._prune(Side.jack, equilibrium, generation)
    assert [p.name for p in networks(r, Side.jack)] == ["main-3", "exploiter-4"]
    assert r.player(policeExploiter.id).active  # the other side is left alone


def test_pruning_counts_only_networks(tmp_path, monkeypatch):
    lg = newLeague(tmp_path, monkeypatch, maxNetworks=2, pruneAfter=1)
    r = lg.registry
    bots = [r.addPlayer(Side.police, PlayerKind.bot, name) for name in names(Side.police)]
    first = r.addPlayer(Side.police, PlayerKind.network, "first", path="first.pt")
    latest = addChampion(r, Side.police, "latest")
    jack = r.addPlayer(Side.jack, PlayerKind.network, "jack", path="jack.pt")
    everyone = bots + [first, latest]
    generation = startMixes(r, [{**{p.id: 0.0 for p in everyone}, jack.id: 1.0}])
    equilibrium = Equilibrium(
        weights={Side.police: {p.id: 0.0 for p in everyone}, Side.jack: {jack.id: 1.0}},
        ratings={Side.police: {p.id: 0.0 for p in everyone}, Side.jack: {jack.id: 0.5}},
        value=0.5,
    )
    lg._prune(Side.police, equilibrium, generation)
    assert len(r.players(Side.police)) == 4  # two networks and two bots: nothing to prune
    lg.config.maxNetworks = 1
    lg._prune(Side.police, equilibrium, generation)
    assert [p.name for p in r.players(Side.police)] == names(Side.police) + ["latest"]
    assert r.player(jack.id).active  # the other side is left alone


def test_each_generation_records_the_mix_it_starts_from(tmp_path, monkeypatch):
    lg = newLeague(tmp_path, monkeypatch, score=byStrength(laterChampionsAreStronger))
    lg.run(generations=2)
    r = lg.registry
    for g in (1, 2):
        mix = r.startMix(g)
        before = [p for p in r.players(activeOnly=False) if p.generation is None or p.generation < g]
        assert set(mix) == {p.id for p in before}  # everyone in the population, zero weights included
        for side in Side:
            assert sum(mix[p.id] for p in before if p.side == side) == pytest.approx(1.0)
    assert lg._startMix(r.openGeneration()) == r.startMix(3)  # recorded once: a resumed generation reuses it


def test_a_young_league_prunes_nothing(tmp_path, monkeypatch):
    lg = newLeague(tmp_path, monkeypatch, score=byStrength(laterChampionsAreStronger), maxNetworks=0, pruneAfter=3)
    lg.run(generations=2)  # nobody has been outside the mix at the start of three generations yet
    assert all(len(networks(lg.registry, side)) == 4 for side in Side)


def test_pruning_never_drops_a_bot_the_latest_main_or_the_current_exploiter_in_a_league(tmp_path, monkeypatch):
    lg = newLeague(
        tmp_path, monkeypatch, score=byStrength(laterChampionsAreStronger), maxNetworks=0, exploiterSpan=2, pruneAfter=1
    )
    lg.run(generations=4)
    r = lg.registry
    for side in Side:
        kept = {r.latestChampion(side, Role.main).id, r.latestChampion(side, Role.exploiter).id}
        active = {p.id for p in networks(r, side)}
        assert kept <= active and len(active) < len(networks(r, side, activeOnly=False))  # some were pruned
        assert [p.name for p in r.players(side) if p.kind == PlayerKind.bot] == names(side)


# ---------- 9. standings and TensorBoard ----------


def standingsRows(text: str, side: Side) -> list[list[str]]:
    """A side's rows of the standings, split into their fields."""
    lines = text.splitlines()
    start = lines.index(f"{side.value}:   rating  weight   worst  role") + 1
    end = next(i for i in range(start, len(lines)) if not lines[i].startswith("  "))
    return [line.split() for line in lines[start:end]]


def test_standings_list_each_side_best_first_with_worst_case_role_and_path(tmp_path, monkeypatch):
    jackImport = saveCheckpoint(tmp_path / "seeds" / "jack-seed.pt", Side.jack)
    lg = newLeague(tmp_path, monkeypatch, score=byStrength(laterChampionsAreStronger), imports=[str(jackImport)])
    lg.bootstrap()
    assert standings(lg.registry).splitlines()[-1] == "0 generations, 10 matches"
    lg.run(generations=1)
    r = lg.registry
    text = standings(r)
    table = MetaGame.of(r.players(Side.jack), r.players(Side.police), r.matches())
    assert text.splitlines()[0] == "jack:   rating  weight   worst  role"
    for side in Side:
        ranked = sorted(r.players(side), key=lambda p: (-p.rating, p.id))
        rows = standingsRows(text, side)
        assert len(rows) == len(ranked)
        for player, row in zip(ranked, rows, strict=False):
            role = player.role.value if player.role else player.kind.value
            fields = [
                f"{player.rating:.0%}",
                f"{player.weight:.0%}",
                f"{table.worstCase(player):.0%}",
                role,
                player.name,
            ]
            assert row == fields + ([player.path] if player.kind == PlayerKind.network else [])
    assert {row[3] for row in standingsRows(text, Side.jack)} == {"bot", "network", "main", "exploiter"}
    value = r.generations()[0].value
    assert text.splitlines()[-1] == f"1 generations, Jack's equilibrium win rate {value:.0%}, {r.matchCount()} matches"


def test_standings_show_no_worst_case_while_some_pairs_havent_played(tmp_path):
    r = Registry(tmp_path / "league.sqlite")
    jack = r.addPlayer(Side.jack, PlayerKind.bot, "evasive")
    police = r.addPlayer(Side.police, PlayerKind.bot, "random")
    r.addMatch(jack.id, police.id, games=10, jackWins=7, arrests=1, seed=0)
    assert [row[2] for row in standingsRows(standings(r), Side.jack)] == ["70%"]
    assert [row[2] for row in standingsRows(standings(r), Side.police)] == ["30%"]
    addChampion(r, Side.police, "police-main-1")  # joined, hasn't played yet
    text = standings(r)
    assert [row[2:4] for row in standingsRows(text, Side.jack)] == [["-", "bot"]]
    assert sorted(row[2:5] for row in standingsRows(text, Side.police)) == [
        ["-", "bot", "random"],
        ["-", "main", "police-main-1"],
    ]


def isMain(spec: str) -> bool:
    """Whether this checkpoint is a main's snapshot (fake training)."""
    return generationOf(spec) is not None and not isExploiter(spec)


def networkVsBots(jack: str, police: str) -> float:
    """Jack networks win 80% against the random police and 30% against the
    heuristic; police networks hold the Jack bots to 20%; bots play pennies."""
    if isNetwork(jack) and isNetwork(police):
        return 0.5
    if isNetwork(jack):
        return 0.8 if police == "random" else 0.3
    if isNetwork(police):
        return 0.2
    return penniesScore(jack, police)


def exploitersBeatTheMains(jack: str, police: str) -> float:
    """networkVsBots, except that an exploiter wins 90% of its games against the other side's mains."""
    if isExploiter(jack) and isMain(police):
        return 0.9
    if isMain(jack) and isExploiter(police):
        return 0.1
    return networkVsBots(jack, police)


def tensorBoardEvents(tmp_path: Path, name: str):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    events = EventAccumulator(str(tmp_path / "tb" / f"league-{name}"))
    events.Reload()
    return events


def test_tensorboard_records_the_league_curves(tmp_path, monkeypatch):
    trainer = FakeTrainer(tmp_path / "runs", rate=ratesByRole(0.7, lambda generation: 0.6), randomRate=0.2)
    lg = newLeague(tmp_path, monkeypatch, name="tb", score=exploitersBeatTheMains, trainer=trainer)
    lg.run(generations=2)
    r = lg.registry
    events = tensorBoardEvents(tmp_path, "tb")

    def last(tag):
        return events.Scalars(tag)[-1].value

    expected = {"league/value"}
    for side in Side:
        expected |= {f"league/{side.value}_population", f"league/{side.value}_support"}
        expected |= {f"bots/{side.value}_{name}_rating" for name in names(side)}
        expected |= {f"train/{side.value}_{role.value}_{rate}" for role in Role for rate in ("rate", "random_rate")}
        expected |= {f"main/{side.value}_rating", f"main/{side.value}_worst_case"}
        expected |= {f"yardstick/{side.value}_vs_{name}" for name in names(side.opponent)}
        expected |= {f"exploit/{side.value}_exploiter_vs_main", f"psro/{side.value}_main_gain"}
    expected |= {"psro/nash_conv"}
    assert set(events.Tags()["scalars"]) == expected

    assert [(e.step, e.value) for e in events.Scalars("league/value")] == [
        (g.id, pytest.approx(g.value, abs=1e-6)) for g in r.generations()
    ]
    for side in Side:
        members = r.players(side)
        assert [e.step for e in events.Scalars(f"league/{side.value}_population")] == [1, 2]
        assert last(f"league/{side.value}_population") == len(members)
        assert last(f"league/{side.value}_support") == sum(1 for p in members if p.weight > MIN_WEIGHT)
        assert [e.step for e in events.Scalars(f"train/{side.value}_exploiter_rate")] == [1, 2]
        assert last(f"train/{side.value}_main_rate") == pytest.approx(0.7)
        assert last(f"train/{side.value}_exploiter_rate") == pytest.approx(0.6)
        assert last(f"train/{side.value}_main_random_rate") == pytest.approx(0.2)
        assert last(f"train/{side.value}_exploiter_random_rate") == pytest.approx(0.2)
        assert last(f"main/{side.value}_rating") == pytest.approx(r.latestChampion(side).rating, abs=1e-6)
        assert last(f"main/{side.value}_worst_case") == pytest.approx(0.1)  # against the other side's exploiters
        assert last(f"exploit/{side.value}_exploiter_vs_main") == pytest.approx(0.9)
        for bot in (p for p in members if p.kind == PlayerKind.bot):
            assert last(f"bots/{side.value}_{bot.name}_rating") == pytest.approx(bot.rating, abs=1e-6)
    assert last("yardstick/jack_vs_random") == pytest.approx(0.8)
    assert last("yardstick/jack_vs_heuristic") == pytest.approx(0.3)
    table = MetaGame.of(r.players(Side.jack), r.players(Side.police), r.matches())
    gains = [table.gain(r.latestChampion(side), r.startMix(2)) for side in Side]
    assert [last(f"psro/{side.value}_main_gain") for side in Side] == pytest.approx(gains, abs=1e-6)
    assert last("psro/nash_conv") == pytest.approx(sum(gains), abs=1e-6)
    assert [e.step for e in events.Scalars("psro/nash_conv")] == [1, 2]
    assert all(last(f"yardstick/police_vs_{name}") == pytest.approx(0.8) for name in names(Side.jack))


def test_tensorboard_without_exploiters_records_no_exploiter_curves(tmp_path, monkeypatch):
    lg = newLeague(tmp_path, monkeypatch, name="tb-mains", score=networkVsBots, exploiters=False)
    lg.run(generations=1)
    tags = set(tensorBoardEvents(tmp_path, "tb-mains").Tags()["scalars"])
    assert not any("exploit" in tag for tag in tags)
    for side in Side:
        assert {
            f"train/{side.value}_main_rate",
            f"train/{side.value}_main_random_rate",
            f"main/{side.value}_rating",
            f"main/{side.value}_worst_case",
        } <= tags


# ---------- 10. the command line ----------


def recordLeagueRuns(runs: list) -> Callable:
    """Stands in for League in the CLI: records (config, generations) instead of running."""

    def makeLeague(config, log):
        def run(generations):
            runs.append((config, generations))

        return SimpleNamespace(run=run)

    return makeLeague


def test_cli_imports_take_several_checkpoints(tmp_path, monkeypatch):
    monkeypatch.setattr(league_config, "LEAGUES", tmp_path / "leagues")
    runs = []
    monkeypatch.setattr(cli, "League", recordLeagueRuns(runs))
    cli.main(["--name", "cli", "--generations", "2", "--imports", "a.pt", "b/best.pt", "--max-networks", "5"])
    cli.main(["--name", "plain"])
    (config, generations), (plain, forever) = runs
    assert config.imports == ["a.pt", "b/best.pt"] and generations == 2
    assert config.maxNetworks == 5 and config.dir == tmp_path / "leagues" / "cli"
    assert plain.imports == [] and forever == 0 and plain.network == NetworkSpec() and plain.trainEval == 40


def test_cli_swaps_the_plain_networks(tmp_path, monkeypatch):
    monkeypatch.setattr(league_config, "LEAGUES", tmp_path / "leagues")
    runs = []
    monkeypatch.setattr(cli, "League", recordLeagueRuns(runs))
    cli.main(["--name", "gat", "--net", "gat", "--layers", "2"])
    ((config, _),) = runs
    assert config.network == NetworkSpec("gat", hidden=64, layers=2)


def test_cli_sets_the_roles_start_checkpoints_and_shares(tmp_path, monkeypatch):
    monkeypatch.setattr(league_config, "LEAGUES", tmp_path / "leagues")
    runs = []
    monkeypatch.setattr(cli, "League", recordLeagueRuns(runs))
    cli.main(
        [
            "--name",
            "roles",
            "--no-exploiters",
            "--start-jack",
            "seeds/jack.pt",
            "--start-police",
            "seeds/cop.pt",
            "--exploiter-target",
            "0.8",
            "--exploiter-span",
            "5",
            "--nash-share",
            "0.5",
            "--uniform-share",
            "0",
        ]
    )
    cli.main(["--name", "defaults"])
    cli.main(["--name", "on", "--no-exploiters", "--exploiters"])  # the last one counts
    (config, _), (defaults, _), (on, _) = runs
    assert not config.exploiters and (config.startJack, config.startPolice) == ("seeds/jack.pt", "seeds/cop.pt")
    assert (config.exploiterTarget, config.exploiterSpan, config.nashShare, config.uniformShare) == (0.8, 5, 0.5, 0.0)
    assert (config.mainShare, config.exploiterShare) == (0.2, 0.2)
    assert defaults.exploiters and (defaults.startJack, defaults.startPolice) == ("", "")
    assert (defaults.nashShare, defaults.mainShare, defaults.exploiterShare, defaults.uniformShare) == (
        0.4,
        0.2,
        0.2,
        0.2,
    )
    assert (defaults.exploiterTarget, defaults.exploiterSpan) == (0.7, 3)
    assert on.exploiters


def test_cli_status_prints_the_standings(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(league_config, "LEAGUES", tmp_path / "leagues")
    r = Registry(tmp_path / "leagues" / "shown" / "league.sqlite")
    r.addPlayer(Side.jack, PlayerKind.bot, "evasive")
    r.addPlayer(Side.police, PlayerKind.network, "run-1", path="run-1/best.pt")
    cli.main(["--name", "shown", "--status"])
    printed = capsys.readouterr().out
    assert printed == standings(r) + "\n"
    assert "evasive" in printed and "run-1/best.pt" in printed


# ---------- 11. training for the league ----------


def test_full_budget_flag_disables_the_early_stop():
    assert train.parseArgs(["--full-budget"]).full_budget
    assert not train.parseArgs([]).full_budget


# ---------- PolicyMix and matches ----------


def test_policy_mix_draws_one_member_per_episode_and_pickles():
    mix = PolicyMix([make(Side.police, "random"), make(Side.police, "heuristic")], [1, 3])
    assert mix.side == Side.police and mix.readsBelief and mix.weights == [0.25, 0.75]
    rng, seen = random.Random(0), set()
    for _ in range(40):
        mix.startEpisode(rng)
        seen.add(mix.current.name)
    assert seen == {"RandomPolicy", "HeuristicPolice"}
    assert pickle.loads(pickle.dumps(mix)).weights == [0.25, 0.75]


def test_policy_mix_draws_follow_the_weights():
    members = [FixedPolicy(Side.jack, i) for i in range(3)]
    mix = PolicyMix(members, [2, 3, 5])
    rng, counts = random.Random(1), [0, 0, 0]
    for _ in range(2000):
        mix.startEpisode(rng)
        counts[mix.act(None, rng)] += 1
    assert [c / 2000 for c in counts] == pytest.approx([0.2, 0.3, 0.5], abs=0.035)
    assert [m.episodes for m in members] == counts  # only the drawn member starts an episode


def test_policy_mix_normalises_weights_and_never_draws_a_zero_weight():
    mix = PolicyMix([FixedPolicy(Side.police, 0), FixedPolicy(Side.police, 1)], [0, 7])
    assert mix.weights == [0.0, 1.0] and mix.name == "mix of 2"
    rng = random.Random(0)
    for _ in range(50):
        mix.startEpisode(rng)
        assert mix.act(None, rng) == 1
    assert sum(PolicyMix([FixedPolicy(Side.jack, 0)] * 3, [0.1, 0.2, 0.3]).weights) == pytest.approx(1.0)


def test_policy_mix_is_reproducible_for_a_seed():
    def draws(seed):
        mix, rng = PolicyMix([FixedPolicy(Side.jack, i) for i in range(4)], [1, 1, 1, 1]), random.Random(seed)
        out = []
        for _ in range(30):
            mix.startEpisode(rng)
            out.append(mix.act(None, rng))
        return out

    assert draws(3) == draws(3) and draws(3) != draws(4)


def test_policy_mix_rejects_bad_members():
    with pytest.raises(ValueError, match="one side"):
        PolicyMix([FixedPolicy(Side.jack, 0), FixedPolicy(Side.police, 0)], [1, 1])
    with pytest.raises(ValueError):
        PolicyMix([], [])
    with pytest.raises(ValueError):
        PolicyMix([FixedPolicy(Side.jack, 0)], [1, 2])


def test_policy_mix_reads_the_belief_iff_a_member_does(tmp_path):
    assert not PolicyMix([make(Side.police, "random")], [1]).readsBelief
    assert PolicyMix([make(Side.police, "random"), make(Side.police, "heuristic")], [9, 1]).readsBelief
    assert not PolicyMix([make(Side.jack, n) for n in names(Side.jack)], [1] * len(names(Side.jack))).readsBelief
    lg = League(
        LeagueConfig(name="test-mix", dir=tmp_path, network=NetworkSpec(hidden=8)), trainer=None, log=lambda line: None
    )
    police = make(Side.police, str(lg._plainPath(Side.police)))
    jack = make(Side.jack, str(lg._plainPath(Side.jack)))
    assert PolicyMix([make(Side.police, "random"), police], [1, 1]).readsBelief
    assert not PolicyMix([make(Side.jack, "random"), jack], [1, 1]).readsBelief


def test_policy_mix_plays_real_games_and_pickles(tmp_path):
    lg = League(
        LeagueConfig(name="test-mix", dir=tmp_path, network=NetworkSpec(hidden=8)), trainer=None, log=lambda line: None
    )
    net = make(Side.police, str(lg._plainPath(Side.police)))
    mix = PolicyMix([make(Side.police, "heuristic"), net], [1, 1])
    copy = pickle.loads(pickle.dumps(mix))
    assert copy.weights == mix.weights and [m.name for m in copy.members] == [m.name for m in mix.members]
    assert copy.readsBelief and copy.side == Side.police
    res = matches.play(make(Side.jack, "shortest_path"), copy, games=2, seed=5)
    assert res.games == 2


def test_matches_are_reproducible():
    a = matches.play(make(Side.jack, "shortest_path"), make(Side.police, "random"), games=3, seed=7)
    b = matches.play(make(Side.jack, "shortest_path"), make(Side.police, "random"), games=3, seed=7)
    assert a == b and a.games == 3 and 0 <= a.jackWins <= 3


def test_checkpoint_paths_inside_server_are_recorded_relative(tmp_path):
    inside = SERVER / "training" / "checkpoints" / "run" / "best.pt"
    assert portable(inside) == "training/checkpoints/run/best.pt"
    assert portable(tmp_path / "x.pt") == str(tmp_path / "x.pt")  # outside server/: unchanged


# ---------- the deployment pick ----------


def test_deployment_scores_rate_every_active_main_against_every_opponent_it_played(tmp_path, monkeypatch):
    lg = newLeague(tmp_path, monkeypatch, score=networkVsBots, exploiters=False)
    lg.run(generations=2)
    r = lg.registry
    scores = deploymentScores(r, Side.jack)
    assert {p.id for p, _, _, _ in scores} == {p.id for p in r.players(Side.jack) if p.role == Role.main}
    for main, worst, average, opponents in scores:  # random police 80%, heuristic 30%, police networks 50%
        played = {m.policeId for m in r.matches() if m.jackId == main.id}
        assert opponents == len(played)
        assert worst == pytest.approx(0.3)
        assert 0.3 < average < 0.8


def test_deployment_scores_count_opponents_since_pruned(tmp_path, monkeypatch):
    lg = newLeague(tmp_path, monkeypatch, score=networkVsBots, maxNetworks=2, pruneAfter=1)
    lg.run(generations=3)
    r = lg.registry
    for main, _, _, opponents in deploymentScores(r, Side.police):
        played = {m.jackId for m in r.matches() if m.policeId == main.id}
        assert opponents == len(played) > len(r.players(Side.jack))  # some opponents were pruned since


def test_deployment_scores_leave_out_pruned_mains(tmp_path, monkeypatch):
    lg = newLeague(tmp_path, monkeypatch, score=networkVsBots, maxNetworks=0, pruneAfter=1)
    lg.run(generations=3)
    r = lg.registry
    for side in Side:
        mains = [p for p in r.players(side, activeOnly=False) if p.role == Role.main]
        retired = {p.id for p in mains if not p.active}
        assert retired  # some mains were pruned ...
        assert {p.id for p, _, _, _ in deploymentScores(r, side)} == {
            p.id for p in mains if p.active
        }  # ... and left out


def test_deployment_scores_put_the_best_worst_case_first(tmp_path, monkeypatch):
    def laterPoliceMainsHoldBetter(jack: str, police: str) -> float:
        generation = generationOf(police)
        if generation is not None and "/runs/" in police and "exploiter" not in police:
            return 0.6 - 0.2 * generation  # generation 1 concedes 40%, generation 2 concedes 20%
        return networkVsBots(jack, police)

    lg = newLeague(tmp_path, monkeypatch, score=laterPoliceMainsHoldBetter, exploiters=False)
    lg.run(generations=2)
    scores = deploymentScores(lg.registry, Side.police)
    assert [p.generation for p, _, _, _ in scores] == [2, 1]
    assert [worst for _, worst, _, _ in scores] == [pytest.approx(0.8), pytest.approx(0.6)]


def test_export_copies_each_sides_pick_with_a_summary(tmp_path, monkeypatch):
    lg = newLeague(tmp_path, monkeypatch, score=networkVsBots)
    lg.run(generations=2)
    r = lg.registry
    summary = export(r, tmp_path / "deploy")
    for side in Side:
        pick, worst, _, _ = deploymentScores(r, side)[0]
        copied = tmp_path / "deploy" / f"{side.value}.pt"
        assert copied.read_bytes() == Path(pick.path).read_bytes()
        assert f"{side.value}: {pick.name}" in summary and f"worst case {worst:.0%}" in summary
    assert (tmp_path / "deploy" / "pick.txt").read_text() == summary + "\n"


def test_export_before_any_generation_says_so(tmp_path, monkeypatch):
    lg = newLeague(tmp_path, monkeypatch)
    lg.bootstrap()
    summary = export(lg.registry, tmp_path / "deploy")
    assert "jack: no main yet" in summary and "police: no main yet" in summary
    assert not (tmp_path / "deploy" / "jack.pt").exists()


def test_standings_list_the_deployment_pick(tmp_path, monkeypatch):
    lg = newLeague(tmp_path, monkeypatch, score=networkVsBots, exploiters=False)
    lg.run(generations=1)
    lines = standings(lg.registry).splitlines()
    header = next(i for i, line in enumerate(lines) if line.startswith("jack deployment pick"))
    main = lg.registry.latestChampion(Side.jack)
    worst, average, opponents, name, path = lines[header + 1].split()
    assert (worst, name, path) == ("30%", main.name, main.path) and int(opponents) == len(
        lg.registry.players(Side.police)
    )


def test_cli_best_exports_the_pick(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(league_config, "LEAGUES", tmp_path / "leagues")
    monkeypatch.setattr(cli, "DEPLOY", tmp_path / "deploy")
    lg = newLeague(tmp_path, monkeypatch, score=networkVsBots, name="cli-best")
    lg.config.dir = tmp_path / "leagues" / "cli-best"
    lg.registry = Registry(lg.config.dir / "league.sqlite")
    lg.run(generations=1)
    cli.main(["--name", "cli-best", "--best"])
    out = capsys.readouterr().out
    assert "deployment pick" in out
    assert (tmp_path / "deploy" / "cli-best" / "jack.pt").exists() and (
        tmp_path / "deploy" / "cli-best" / "police.pt"
    ).exists()
