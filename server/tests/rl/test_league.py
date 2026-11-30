"""The self-play league (training/league): PSRO with a Nash meta-solver.

The meta-solver (nash, meta_game), the registry, the league loop with scripted
matches and training (tests/rl/league_fakes), its records, the CLI, and the
opponent mix (PolicyMix). No test trains a network."""

import math
import pickle
import random
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, List, Optional

import numpy as np
import pytest
import torch
from sqlalchemy.exc import IntegrityError

pytest.importorskip("tianshou")  # needs the train group

from rl import checkpoints
from rl.env import WhitechapelEnv
from rl.networks import build
from rl.policies import PolicyMix, make, names
from rl.side import Side
from training import train
from training.league import __main__ as cli
from training.league import league_config, matches, nash
from training.league.equilibrium import Equilibrium
from training.league.league import MIN_WEIGHT, League
from training.league.league_config import LeagueConfig
from training.league.matches import play as playRealMatch  # before any test replaces matches.play
from training.league.meta_game import MetaGame
from training.league.models import Match, Player, PlayerKind
from training.league.paths import SERVER, portable
from training.league.registry import Registry
from training.league.standings import standings
from tests.rl.league_fakes import FakeMatches, FakeTrainer, FixedPolicy, specOf


# ---------- fixtures and helpers ----------

@pytest.fixture(autouse=True)
def tensorBoardInTmp(tmp_path, monkeypatch):
    """League runs write their TensorBoard scalars under tmp_path, never training/logs/tb."""
    monkeypatch.setattr(train, "TB_LOGS", tmp_path / "tb")


def isNetwork(spec: str) -> bool:
    return spec.endswith(".pt")


def generationOf(spec: str) -> Optional[int]:
    """The generation whose (fake) training produced this checkpoint; None: not a champion."""
    found = re.search(r"-g(\d+)-(jack|police)/last\.pt$", spec)
    return int(found.group(1)) if found else None


def evenScore(jack: str, police: str) -> float:
    return 0.5


# Matching pennies between two Jack bots and the two police bots; the other two
# Jack bots never win. Its equilibrium (unique): Jack evasive 40%, wander 60%;
# police random 30%, heuristic 70%; Jack wins 48%.
PENNIES = {
    ("evasive", "random"): 0.9, ("evasive", "heuristic"): 0.3,
    ("wander", "random"): 0.2, ("wander", "heuristic"): 0.6,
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
    """A hidden strength: bots 0, imports 0.5, a champion its generation."""
    generation = generationOf(spec)
    if generation is not None:
        return float(generation)
    return 0.5 if isNetwork(spec) else 0.0


def newLeague(tmp_path: Path, monkeypatch, score=penniesScore, play: Optional[FakeMatches] = None,
              trainer: Optional[FakeTrainer] = None, name: str = "test", **config) -> League:
    """A league in tmp_path/league with scripted matches and training. The fakes
    are on `.play` and `.fakeTrainer`, the log lines on `.lines`."""
    play = play or FakeMatches(score)
    monkeypatch.setattr(matches, "play", play)
    trainer = trainer or FakeTrainer(tmp_path / "runs")
    config.setdefault("evalGames", 10)
    config.setdefault("hidden", 8)
    lines: List[str] = []
    league = League(LeagueConfig(name=name, dir=tmp_path / "league", **config), trainer=trainer, log=lines.append)
    league.play, league.fakeTrainer, league.lines = play, trainer, lines
    return league


def saveCheckpoint(path: Path, side: Side, hidden: int = 8, layers: int = 2) -> Path:
    """A GNN checkpoint with random weights, as a training run would save it."""
    env = WhitechapelEnv()
    actor, critic = build("gnn", side, env.observation_space(side), env.action_space(side).n, hidden, layers)
    checkpoints.save(path, side, actor, critic, "gnn", hidden, layers, {"run": path.parent.name})
    return path


def networks(registry: Registry, side: Side, activeOnly: bool = True) -> List[Player]:
    return [p for p in registry.players(side, activeOnly=activeOnly) if p.kind == PlayerKind.network]


def champions(registry: Registry, generation: int) -> List[Player]:
    return [p for p in registry.players(activeOnly=False) if p.generation == generation]


def weightsNow(registry: Registry, side: Side) -> dict:
    """The stored weights of a side's active players, by spec (values, not live objects)."""
    return {p.spec: p.weight for p in registry.players(side)}


def solveNow(registry: Registry) -> Equilibrium:
    return MetaGame.of(registry.players(Side.jack), registry.players(Side.police), registry.matches()).solve()


def addChampion(registry: Registry, side: Side, run: str) -> Player:
    """A champion of a new generation, recorded as the league records one."""
    generation = registry.openGeneration()
    response = registry.startResponse(generation.id, side, None, "plain.pt")
    registry.finishResponse(response.id, run, f"{run}/best.pt", 0.5, 0.1)
    champion = registry.addChampion(registry.response(generation.id, side))
    registry.finishGeneration(generation.id, 0.5)
    return champion


def transientPlayers(side: Side, count: int, firstId: int) -> List[Player]:
    """Players outside any database: MetaGame only needs their ids."""
    return [Player(id=firstId + i, side=side, kind=PlayerKind.bot, name=f"{side.value}-{i}") for i in range(count)]


def matchesOf(jacks: List[Player], police: List[Player], wins, games: int = 100) -> List[Match]:
    """One match per pair with Jack's share of the games from `wins[j][p]`."""
    return [Match(jackId=jack.id, policeId=cop.id, games=games, jackWins=round(wins[j][p] * games), arrests=0, seed=0)
            for j, jack in enumerate(jacks) for p, cop in enumerate(police)]


def metaGameOf(wins) -> MetaGame:
    jacks = transientPlayers(Side.jack, len(wins), firstId=1)
    police = transientPlayers(Side.police, len(wins[0]), firstId=100)
    return MetaGame.of(jacks, police, matchesOf(jacks, police, wins))


ROCK_PAPER_SCISSORS = [[0.5, 1.0, 0.0],
                       [0.0, 0.5, 1.0],
                       [1.0, 0.0, 0.5]]

PENNIES_TABLE = [[0.9, 0.3],
                 [0.2, 0.6]]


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
    wins = [[0.8, 0.6],  # Jack 0 beats Jack 1 against every police player
            [0.3, 0.2]]  # police 1 beats police 0 against every Jack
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


def test_meta_game_ignores_matches_of_players_outside_it():
    jacks, police = transientPlayers(Side.jack, 1, 1), transientPlayers(Side.police, 1, 10)
    played = [Match(jackId=1, policeId=10, games=10, jackWins=3, arrests=0, seed=1),
              Match(jackId=1, policeId=99, games=10, jackWins=10, arrests=0, seed=2)]  # a retired player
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
        (jack.id, police.id, 10, 7, 2, 123), (jack.id, police.id, 4, 0, 4, 124)]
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
    started = r.startResponse(generation.id, Side.jack, None, "plain-jack.pt")
    again = r.startResponse(generation.id, Side.jack, parent.id, "parent.pt")  # after a crash
    assert again.id == started.id and (again.parentId, again.init) == (parent.id, "parent.pt")
    police = r.startResponse(generation.id, Side.police, None, "plain-police.pt")
    assert police.id != started.id
    assert [(b.side, b.init) for b in r.responses()] == [(Side.jack, "parent.pt"), (Side.police, "plain-police.pt")]
    assert [b.id for b in r.responses(Side.police)] == [police.id]
    assert r.response(generation.id, Side.jack).run is None and r.response(generation.id + 1, Side.jack) is None


def test_registry_finish_response_records_the_run(tmp_path):
    r = Registry(tmp_path / "league.sqlite")
    generation = r.openGeneration()
    response = r.startResponse(generation.id, Side.police, None, "plain-police.pt")
    assert response.trained is None
    r.finishResponse(response.id, "run-7", "run-7/best.pt", 0.61, 0.2)
    done = r.response(generation.id, Side.police)
    assert (done.run, done.path, done.trainRate, done.randomRate) == ("run-7", "run-7/best.pt", 0.61, 0.2)
    assert done.trained is not None and done.championId is None


def test_registry_add_champion_joins_the_population_and_records_it(tmp_path):
    r = Registry(tmp_path / "league.sqlite")
    parent = r.addPlayer(Side.jack, PlayerKind.network, "parent", path="parent.pt")
    generation = r.openGeneration()
    response = r.startResponse(generation.id, Side.jack, parent.id, "parent.pt")
    r.finishResponse(response.id, "run-1", "run-1/best.pt", 0.6, 0.1)
    champion = r.addChampion(r.response(generation.id, Side.jack))
    assert r.response(generation.id, Side.jack).championId == champion.id
    assert (champion.side, champion.kind, champion.name, champion.path) == (
        Side.jack, PlayerKind.network, "run-1", "run-1/best.pt")
    assert (champion.parentId, champion.generation, champion.active) == (parent.id, generation.id, True)
    r.close()
    reopened = Registry(tmp_path / "league.sqlite")
    assert reopened.response(generation.id, Side.jack).championId == champion.id  # one transaction, committed


def test_registry_latest_champion_is_from_the_most_recent_generation(tmp_path):
    r = Registry(tmp_path / "league.sqlite")
    assert r.latestChampion(Side.jack) is None
    first = addChampion(r, Side.jack, "jack-1")
    police = addChampion(r, Side.police, "police-2")
    second = addChampion(r, Side.jack, "jack-3")
    assert r.latestChampion(Side.jack).id == second.id != first.id
    assert r.latestChampion(Side.police).id == police.id
    unfinished = r.openGeneration()
    r.startResponse(unfinished.id, Side.jack, second.id, second.path)  # training, no champion yet
    assert r.latestChampion(Side.jack).id == second.id


def test_registry_best_is_the_top_rated_active_network_older_on_a_tie(tmp_path):
    r = Registry(tmp_path / "league.sqlite")
    assert r.best(Side.jack) is None
    bot = r.addPlayer(Side.jack, PlayerKind.bot, "evasive")
    a = r.addPlayer(Side.jack, PlayerKind.network, "a", path="a.pt")
    b = r.addPlayer(Side.jack, PlayerKind.network, "b", path="b.pt")
    top = r.addPlayer(Side.jack, PlayerKind.network, "top", path="top.pt")
    cop = r.addPlayer(Side.police, PlayerKind.network, "cop", path="cop.pt")
    r.setEquilibrium(Equilibrium(weights={Side.jack: {bot.id: 0.5, a.id: 0.2, b.id: 0.2, top.id: 0.1},
                                          Side.police: {cop.id: 1.0}},
                                 ratings={Side.jack: {bot.id: 0.9, a.id: 0.4, b.id: 0.4, top.id: 0.6},
                                          Side.police: {cop.id: 0.99}},
                                 value=0.5))
    assert r.best(Side.jack).id == top.id  # bots don't count
    assert r.best(Side.jack, kind=None).id == bot.id and r.best(Side.jack, kind=PlayerKind.bot).id == bot.id
    r.retire(top.id)
    assert r.best(Side.jack).id == a.id  # a tie: the older one


def test_registry_set_equilibrium_stores_every_rating_and_weight(tmp_path):
    r = Registry(tmp_path / "league.sqlite")
    jack = r.addPlayer(Side.jack, PlayerKind.bot, "evasive")
    police = r.addPlayer(Side.police, PlayerKind.bot, "heuristic")
    other = r.addPlayer(Side.police, PlayerKind.bot, "random")
    r.setEquilibrium(Equilibrium(weights={Side.jack: {jack.id: 1.0}, Side.police: {police.id: 0.25, other.id: 0.75}},
                                 ratings={Side.jack: {jack.id: 0.3}, Side.police: {police.id: 0.6, other.id: 0.7}},
                                 value=0.3))
    r.close()
    r = Registry(tmp_path / "league.sqlite")
    assert [(p.name, p.weight, p.rating) for p in r.players()] == [
        ("evasive", 1.0, 0.3), ("heuristic", 0.25, 0.6), ("random", 0.75, 0.7)]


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


# ---------- 4. bootstrap ----------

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
    assert weightsNow(r, Side.jack) == pytest.approx({"evasive": 0.4, "random": 0.0, "shortest_path": 0.0,
                                                      "wander": 0.6})
    assert weightsNow(r, Side.police) == pytest.approx({"heuristic": 0.7, "random": 0.3})
    assert {p.name: p.rating for p in jacks} == pytest.approx({"evasive": 0.48, "random": 0.0, "shortest_path": 0.0,
                                                              "wander": 0.48})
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
    lg = newLeague(tmp_path, monkeypatch, imports=[str(twoLayers)], hidden=8, layers=3)
    lg.run(generations=1)
    r = lg.registry
    imported = next(p for p in networks(r, Side.jack) if p.name == "import-old-jack")
    [policeChampion] = networks(r, Side.police)
    assert torch.load(imported.path)["layers"] == 2
    assert torch.load(policeChampion.path)["layers"] == 3  # a copy of the plain police network
    assert r.hasMatch(imported.id, policeChampion.id)
    # the league's matches were scripted: one real game between the two shapes
    result = playRealMatch(make(Side.jack, imported.spec), make(Side.police, policeChampion.spec), games=1, seed=3)
    assert result.games == 1


# ---------- 5. a generation ----------

def test_a_generation_trains_jack_then_the_police(tmp_path, monkeypatch):
    lg = newLeague(tmp_path, monkeypatch, name="order")
    lg.run(generations=1)
    calls = lg.fakeTrainer.calls
    assert [(c.generation, c.side) for c in calls] == [(1, Side.jack), (1, Side.police)]
    assert [c.mix.side for c in calls] == [Side.police, Side.jack]
    assert [c.runPrefix for c in calls] == ["league-order-g1", "league-order-g1"]


def test_each_side_trains_against_the_other_sides_equilibrium_mix(tmp_path, monkeypatch):
    lg = newLeague(tmp_path, monkeypatch)
    lg.run(generations=1)
    jackCall, policeCall = lg.fakeTrainer.calls
    # the pennies equilibrium of the bots; the Jacks without weight are left out
    assert [specOf(m) for m in jackCall.mix.members] == ["heuristic", "random"]
    assert jackCall.mix.weights == pytest.approx([0.7, 0.3])
    assert [specOf(m) for m in policeCall.mix.members] == ["evasive", "wander"]
    assert policeCall.mix.weights == pytest.approx([0.4, 0.6])
    assert any("heuristic 70%, random 30%" in line for line in lg.lines)


def test_the_mix_is_the_equilibrium_from_the_start_of_the_generation(tmp_path, monkeypatch):
    """The police train against the same Jack mix as before Jack's best response
    existed; in every generation the mix holds exactly the opponents with weight."""
    lg = newLeague(tmp_path, monkeypatch, score=byStrength(laterChampionsAreStronger))
    lg.bootstrap()
    for generation in (1, 2, 3):
        startWeights = {side: weightsNow(lg.registry, side) for side in Side}
        lg.run(generations=1)
        for call in lg.fakeTrainer.calls[-2:]:
            expected = {spec: w for spec, w in startWeights[call.side.opponent].items() if w > MIN_WEIGHT}
            mix = dict(zip((specOf(m) for m in call.mix.members), call.mix.weights))
            assert call.generation == generation
            assert mix == pytest.approx(expected)


def test_the_first_generation_starts_from_plain_networks_of_the_configured_shape(tmp_path, monkeypatch):
    lg = newLeague(tmp_path, monkeypatch, hidden=8, layers=1)
    lg.run(generations=1)
    r = lg.registry
    for call in lg.fakeTrainer.calls:
        plain = tmp_path / "league" / f"plain-{call.side.value}.pt"
        assert call.args.init == portable(plain)
        checkpoint = torch.load(plain)
        assert (checkpoint["side"], checkpoint["net"], checkpoint["hidden"], checkpoint["layers"]) == (
            call.side.value, "gnn", 8, 1)
        response = r.response(1, call.side)
        assert (response.parentId, response.init) == (None, portable(plain))
        assert r.player(response.championId).parentId is None
    assert all(p.kind == PlayerKind.bot for p in r.players(activeOnly=False) if p.generation is None)


def test_later_generations_start_from_the_sides_latest_champion(tmp_path, monkeypatch):
    lg = newLeague(tmp_path, monkeypatch)
    lg.run(generations=3)
    r = lg.registry
    for call in lg.fakeTrainer.calls[2:]:
        previous = r.player(r.response(call.generation - 1, call.side).championId)
        assert call.args.init == previous.path
        response = r.response(call.generation, call.side)
        assert (response.parentId, response.init) == (previous.id, previous.path)
        assert r.player(response.championId).parentId == previous.id


def test_the_trainer_gets_the_league_training_args(tmp_path, monkeypatch):
    lg = newLeague(tmp_path, monkeypatch, name="args", budget=3000, epoch=5000, envs=3, trainEval=4, seed=40)
    lg.run(generations=2)
    seeds = {(1, Side.jack): 42, (1, Side.police): 43, (2, Side.jack): 44, (2, Side.police): 45}
    for call in lg.fakeTrainer.calls:
        a = call.args
        assert a.side == call.side.value and a.opponent == "league-mix" and a.episode == "game"
        assert a.full_budget  # a best response trains for the whole budget
        assert a.decisions == 3000 and a.epoch == 3000  # min(epoch, budget)
        assert a.envs == 3 and a.eval_episodes == 4
        assert a.seed == seeds[(call.generation, call.side)]
        assert a.init == lg.registry.response(call.generation, call.side).init
        assert call.runPrefix == f"league-args-g{call.generation}"
    lg = newLeague(tmp_path / "small-epoch", monkeypatch, budget=3000, epoch=1000)
    lg.run(generations=1)
    assert lg.fakeTrainer.calls[0].args.epoch == 1000


def test_both_champions_join_and_play_every_opponent(tmp_path, monkeypatch):
    lg = newLeague(tmp_path, monkeypatch, name="join", evalGames=6)
    lg.bootstrap()
    r = lg.registry
    seen = r.matches()[-1].id
    lg.run(generations=1)
    jack, police = sorted(champions(r, 1), key=lambda p: p.side != Side.jack)
    assert (jack.side, jack.kind, jack.name) == (Side.jack, PlayerKind.network, "league-join-g1-jack")
    assert (police.side, police.kind, police.name) == (Side.police, PlayerKind.network, "league-join-g1-police")
    assert jack.path == portable(tmp_path / "runs" / jack.name / "last.pt")  # the end of the run
    assert r.response(1, Side.jack).championId == jack.id and r.response(1, Side.police).championId == police.id
    new = [(m.jackId, m.policeId) for m in r.matches(after=seen)]
    expected = {(jack.id, p.id) for p in r.players(Side.police)} | {(j.id, police.id) for j in r.players(Side.jack)}
    assert sorted(new) == sorted(expected)  # every new pair once, the champions' own match too
    assert all(m.games == 6 for m in r.matches(after=seen))
    assert jack.games == 6 * len(r.players(Side.police)) and police.games == 6 * len(r.players(Side.jack))


def test_a_generation_stores_ratings_weights_and_its_value(tmp_path, monkeypatch):
    lg = newLeague(tmp_path, monkeypatch, score=byStrength(laterChampionsAreStronger),
                   trainer=FakeTrainer(tmp_path / "runs", rate=0.75, randomRate=0.25))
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
    assert all((b.trainRate, b.randomRate) == (0.75, 0.25) for b in r.responses())
    assert any("generation 2 done: Jack's equilibrium win rate" in line for line in lg.lines)


# ---------- 6. resume ----------

def test_resume_after_a_crash_in_police_training_trains_only_the_police(tmp_path, monkeypatch):
    trainer = FakeTrainer(tmp_path / "runs", failOnce={(1, Side.police)})
    lg = newLeague(tmp_path, monkeypatch, trainer=trainer)
    with pytest.raises(RuntimeError, match="training crashed"):
        lg.run(generations=1)
    r = lg.registry
    assert r.response(1, Side.jack).run is not None and r.response(1, Side.police).run is None
    assert networks(r, Side.jack) == [] and r.generations()[0].finished is None  # nobody joined yet
    jackRun = r.response(1, Side.jack).run
    r.close()

    lg = newLeague(tmp_path, monkeypatch, trainer=trainer)
    lg.run(generations=1)
    r = lg.registry
    assert [(c.generation, c.side) for c in trainer.calls] == [(1, Side.jack), (1, Side.police), (1, Side.police)]
    crashed, resumed = trainer.calls[1], trainer.calls[2]
    assert [specOf(m) for m in resumed.mix.members] == [specOf(m) for m in crashed.mix.members]
    assert resumed.mix.weights == pytest.approx(crashed.mix.weights)
    assert [g.id for g in r.generations()] == [1] and r.generations()[0].finished is not None
    assert len(r.responses()) == 2 and r.response(1, Side.jack).run == jackRun
    assert sorted(p.name for p in champions(r, 1)) == ["league-test-g1-jack", "league-test-g1-police"]
    assert not any("bootstrap" in line for line in lg.lines)


def test_resume_after_a_crash_in_the_matches_plays_only_the_missing_pairs(tmp_path, monkeypatch):
    crashing = FakeMatches(penniesScore,
                           failAt=lambda jack, police, played: generationOf(jack) == 1 and police == "random")
    lg = newLeague(tmp_path, monkeypatch, play=crashing)
    with pytest.raises(RuntimeError, match="match crashed"):
        lg.run(generations=1)
    r = lg.registry
    assert len(champions(r, 1)) == 2 and r.generations()[0].finished is None
    played = {(m.jackId, m.policeId) for m in r.matches()}
    r.close()

    lg = newLeague(tmp_path, monkeypatch, trainer=lg.fakeTrainer)
    lg.run(generations=1)
    r = lg.registry
    allPairs = {(j.id, p.id) for j in r.players(Side.jack) for p in r.players(Side.police)}
    assert len(lg.play.calls) == len(allPairs - played)  # only the missing pairs
    assert r.matchCount() == len(allPairs)
    assert len(champions(r, 1)) == 2 and len(lg.fakeTrainer.calls) == 2  # no retraining, no duplicates
    assert [g.id for g in r.generations()] == [1] and r.generations()[0].finished is not None


# ---------- 7. pruning ----------

def test_pruning_keeps_at_most_max_networks_per_side(tmp_path, monkeypatch):
    lg = newLeague(tmp_path, monkeypatch, score=byStrength(laterChampionsAreStronger), maxNetworks=2)
    for generation in range(1, 5):
        lg.run(generations=1)
        r = lg.registry
        for side in Side:
            active = networks(r, side)
            assert len(active) == min(generation, 2)
            assert r.latestChampion(side).id in [p.id for p in active]
            assert [p.name for p in r.players(side) if p.kind == PlayerKind.bot] == names(side)
    for side in Side:
        assert len(networks(lg.registry, side, activeOnly=False)) == 4  # two of each side retired


def test_pruning_drops_players_outside_the_mix_first_then_the_lowest_rated(tmp_path, monkeypatch):
    lg = newLeague(tmp_path, monkeypatch, maxNetworks=2)
    r = lg.registry
    bot = r.addPlayer(Side.jack, PlayerKind.bot, "evasive")
    inLow = r.addPlayer(Side.jack, PlayerKind.network, "in-low", path="in-low.pt")
    inHigh = r.addPlayer(Side.jack, PlayerKind.network, "in-high", path="in-high.pt")
    outHigh = r.addPlayer(Side.jack, PlayerKind.network, "out-high", path="out-high.pt")
    outLow = r.addPlayer(Side.jack, PlayerKind.network, "out-low", path="out-low.pt")
    latest = addChampion(r, Side.jack, "latest")
    equilibrium = Equilibrium(
        weights={Side.jack: {bot.id: 0.5, inLow.id: 0.3, inHigh.id: 0.2, outHigh.id: 0.0, outLow.id: MIN_WEIGHT / 2,
                             latest.id: 0.0},
                 Side.police: {}},
        ratings={Side.jack: {bot.id: 0.05, inLow.id: 0.2, inHigh.id: 0.6, outHigh.id: 0.9, outLow.id: 0.1,
                             latest.id: 0.0},
                 Side.police: {}},
        value=0.5)
    lg._prune(Side.jack, equilibrium)
    assert [p.name for p in networks(r, Side.jack)] == ["in-high", "latest"]
    assert r.player(bot.id).active  # outside nothing: bots are never pruned
    retired = [line for line in lg.lines if "pruned" in line]
    assert [line.split()[1] for line in retired] == ["out-low", "out-high", "in-low"]


def test_pruning_counts_only_networks(tmp_path, monkeypatch):
    lg = newLeague(tmp_path, monkeypatch, maxNetworks=2)
    r = lg.registry
    bots = [r.addPlayer(Side.police, PlayerKind.bot, name) for name in names(Side.police)]
    first = r.addPlayer(Side.police, PlayerKind.network, "first", path="first.pt")
    latest = addChampion(r, Side.police, "latest")
    jack = r.addPlayer(Side.jack, PlayerKind.network, "jack", path="jack.pt")
    everyone = bots + [first, latest]
    equilibrium = Equilibrium(weights={Side.police: {p.id: 0.0 for p in everyone}, Side.jack: {jack.id: 1.0}},
                              ratings={Side.police: {p.id: 0.0 for p in everyone}, Side.jack: {jack.id: 0.5}},
                              value=0.5)
    lg._prune(Side.police, equilibrium)
    assert len(r.players(Side.police)) == 4  # two networks and two bots: nothing to prune
    lg.config.maxNetworks = 1
    lg._prune(Side.police, equilibrium)
    assert [p.name for p in r.players(Side.police)] == names(Side.police) + ["latest"]
    assert r.player(jack.id).active  # the other side is left alone


def test_pruning_never_drops_a_bot_or_the_latest_champion(tmp_path, monkeypatch):
    lg = newLeague(tmp_path, monkeypatch, score=byStrength(laterChampionsAreStronger), maxNetworks=0)
    lg.run(generations=3)
    r = lg.registry
    for side in Side:
        assert [p.id for p in networks(r, side)] == [r.latestChampion(side).id]
        assert [p.name for p in r.players(side) if p.kind == PlayerKind.bot] == names(side)


# ---------- 8. standings and TensorBoard ----------

def test_standings_list_each_side_best_first_with_paths_and_the_value(tmp_path, monkeypatch):
    lg = newLeague(tmp_path, monkeypatch, score=byStrength(laterChampionsAreStronger))
    lg.bootstrap()
    assert standings(lg.registry).splitlines()[-1] == "0 generations, 8 matches"
    lg.run(generations=1)
    r = lg.registry
    lines = standings(r).splitlines()
    police = lines.index("police:   rating  weight")
    assert lines[0] == "jack:   rating  weight"
    for header, side in ((0, Side.jack), (police, Side.police)):
        ranked = sorted(r.players(side), key=lambda p: (-p.rating, p.id))
        rows = lines[header + 1: header + 1 + len(ranked)]
        for player, row in zip(ranked, rows):
            assert f"{player.rating:.0%}" in row and f"{player.weight:.0%}" in row
            if player.kind == PlayerKind.network:
                assert row.endswith(f"network {player.name}  {player.path}")
            else:
                assert row.endswith(f"bot     {player.name}")
    value = r.generations()[0].value
    assert lines[-1] == f"1 generations, Jack's equilibrium win rate {value:.0%}, {r.matchCount()} matches"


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


def test_tensorboard_records_the_league_curves(tmp_path, monkeypatch):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    lg = newLeague(tmp_path, monkeypatch, name="tb", score=networkVsBots,
                   trainer=FakeTrainer(tmp_path / "runs", rate=0.7, randomRate=0.2))
    lg.run(generations=2)
    r = lg.registry
    events = EventAccumulator(str(tmp_path / "tb" / "league-tb"))
    events.Reload()

    def last(tag):
        return events.Scalars(tag)[-1].value

    expected = {"league/value"}
    for side in Side:
        expected |= {f"league/{side.value}_{name}"
                     for name in ("population", "support", "train_rate", "random_rate", "champion_rating")}
        expected |= {f"bots/{side.value}_{name}_rating" for name in names(side)}
    expected |= {f"yardstick/jack_vs_{name}" for name in names(Side.police)}
    expected |= {f"yardstick/police_vs_{name}" for name in names(Side.jack)}
    assert set(events.Tags()["scalars"]) == expected

    assert [(e.step, e.value) for e in events.Scalars("league/value")] == [
        (g.id, pytest.approx(g.value, abs=1e-6)) for g in r.generations()]
    for side in Side:
        members = r.players(side)
        assert [e.step for e in events.Scalars(f"league/{side.value}_population")] == [1, 2]
        assert last(f"league/{side.value}_population") == len(members)
        assert last(f"league/{side.value}_support") == sum(1 for p in members if p.weight > MIN_WEIGHT)
        assert last(f"league/{side.value}_train_rate") == pytest.approx(0.7)
        assert last(f"league/{side.value}_random_rate") == pytest.approx(0.2)
        assert last(f"league/{side.value}_champion_rating") == pytest.approx(r.latestChampion(side).rating, abs=1e-6)
        for bot in (p for p in members if p.kind == PlayerKind.bot):
            assert last(f"bots/{side.value}_{bot.name}_rating") == pytest.approx(bot.rating, abs=1e-6)
    assert last("yardstick/jack_vs_random") == pytest.approx(0.8)
    assert last("yardstick/jack_vs_heuristic") == pytest.approx(0.3)
    assert all(last(f"yardstick/police_vs_{name}") == pytest.approx(0.8) for name in names(Side.jack))


# ---------- 9. the command line ----------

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
    assert plain.imports == [] and forever == 0 and plain.layers == 3 and plain.trainEval == 40


def test_cli_status_prints_the_standings(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(league_config, "LEAGUES", tmp_path / "leagues")
    r = Registry(tmp_path / "leagues" / "shown" / "league.sqlite")
    r.addPlayer(Side.jack, PlayerKind.bot, "evasive")
    r.addPlayer(Side.police, PlayerKind.network, "run-1", path="run-1/best.pt")
    cli.main(["--name", "shown", "--status"])
    printed = capsys.readouterr().out
    assert printed == standings(r) + "\n"
    assert "evasive" in printed and "run-1/best.pt" in printed


# ---------- 10. training for the league ----------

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
    lg = League(LeagueConfig(name="test-mix", dir=tmp_path, hidden=8), trainer=None, log=lambda line: None)
    police = make(Side.police, str(lg._plainNetwork(Side.police)))
    jack = make(Side.jack, str(lg._plainNetwork(Side.jack)))
    assert PolicyMix([make(Side.police, "random"), police], [1, 1]).readsBelief
    assert not PolicyMix([make(Side.jack, "random"), jack], [1, 1]).readsBelief


def test_policy_mix_plays_real_games_and_pickles(tmp_path):
    lg = League(LeagueConfig(name="test-mix", dir=tmp_path, hidden=8), trainer=None, log=lambda line: None)
    net = make(Side.police, str(lg._plainNetwork(Side.police)))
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
