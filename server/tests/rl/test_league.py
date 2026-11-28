"""The self-play league (training/league): ratings, registry, opponent mix, the loop."""

import pickle
import random
import re
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Optional

import pytest
from sqlalchemy.exc import IntegrityError

pytest.importorskip("tianshou")  # needs the train group

from rl.side import Side
from rl.policies import Policy, PolicyMix, make, names
from training import train
from training.league import matches, ratings
from training.league.league import League
from training.league.league_config import LeagueConfig
from training.league.match_result import MatchResult
from training.league.standings import standings
from training.train_result import TrainResult
from training.league.registry import Registry


def test_elo_is_zero_sum_and_moves_toward_the_result():
    assert ratings.expected(1000, 1000) == pytest.approx(0.5)
    j, p = ratings.update(1000, 1000, jackScore=1.0)
    assert j > 1000 > p and j + p == pytest.approx(2000)
    j, p = ratings.update(1200, 1000, jackScore=ratings.expected(1200, 1000))
    assert (j, p) == pytest.approx((1200, 1000))  # as expected: no change


def test_opponent_weights_favour_hard_opponents_but_keep_everyone():
    w = ratings.opponentWeights(1000, [800, 1000, 1200], oldShare=0.2)
    assert sum(w) == pytest.approx(1.0)
    assert w[0] < w[1] < w[2]  # the strongest opponent comes up most
    assert min(w) >= 0.2 / 3  # nobody is forgotten


def test_registry_records_players_generations_and_resumes(tmp_path):
    r = Registry(tmp_path / "league.sqlite")
    a = r.addPlayer(Side.jack, "network", "a", 1000, path="a.pt")
    b = r.addPlayer(Side.jack, "network", "b", 1100, path="b.pt", parent=a.id)
    r.addPlayer(Side.jack, "bot", "evasive", 1200)
    assert r.best(Side.jack).name == "b" and r.player(b.id).spec == "b.pt"
    assert make(Side.jack, r.players(Side.jack)[-1].spec).name == "EvasiveJack"
    r.retire(b.id)
    assert r.best(Side.jack).name == "a" and len(r.players(Side.jack)) == 2
    g = r.startGeneration(Side.jack, a.id)
    assert r.abandonUnfinished() == 1 and r.generations()[0].accepted == 0
    assert r.lastLearnerSide() is None and g == 1  # an interrupted generation doesn't count
    r.close()
    assert len(Registry(tmp_path / "league.sqlite").players(activeOnly=False)) == 3  # persisted


def test_policy_mix_draws_one_member_per_episode_and_pickles():
    mix = PolicyMix([make(Side.police, "random"), make(Side.police, "heuristic")], [1, 3])
    assert mix.side == Side.police and mix.readsBelief and mix.weights == [0.25, 0.75]
    rng, seen = random.Random(0), set()
    for _ in range(40):
        mix.startEpisode(rng)
        seen.add(mix.current.name)
    assert seen == {"RandomPolicy", "HeuristicPolice"}
    assert pickle.loads(pickle.dumps(mix)).weights == [0.25, 0.75]
    with pytest.raises(ValueError, match="one side"):
        PolicyMix([make(Side.police, "random"), make(Side.jack, "random")], [1, 1])


def test_matches_are_reproducible():
    a = matches.play(make(Side.jack, "shortest_path"), make(Side.police, "random"), games=3, seed=7)
    b = matches.play(make(Side.jack, "shortest_path"), make(Side.police, "random"), games=3, seed=7)
    assert a == b and a.games == 3 and 0 <= a.jackWins <= 3


def test_league_bootstraps_alternates_accepts_rejects_and_prunes(tmp_path, monkeypatch):
    # fast stand-ins: every match ends 40% for Jack; training returns a copy of
    # the parent's checkpoint with a chosen win rate against the mix
    def fakePlay(jack, police, games, seed):
        return MatchResult(games, int(games * 0.4), 0)

    monkeypatch.setattr(matches, "play", fakePlay)
    rates = iter([0.9, 0.1, 0.1])  # gen 1 (jack) passes the hurdle; gens 2, 3 don't

    def fakeTrainer(args, mix, runPrefix):
        assert mix.side == Side(args.side).opponent and args.episode == "game" and args.init
        path = tmp_path / runPrefix / "best.pt"
        path.parent.mkdir()
        path.write_bytes(open(args.init, "rb").read())
        rate = next(rates)
        return TrainResult(runPrefix, path, path, rate, randomRate=0.0, passAt=0.55)

    config = LeagueConfig(name="t", dir=tmp_path / "league", evalGames=2, maxNetworks=1)
    lg = League(config, trainer=fakeTrainer, log=lambda line: None)
    lg.run(generations=3)

    r = lg.registry
    bots = [p for p in r.players(activeOnly=False) if p.kind == "bot"]
    assert len(bots) == 6  # 4 Jack + 2 police scripted policies
    gens = r.generations()
    assert [g.side for g in gens] == ["jack", "police", "jack"]  # sides alternate
    assert gens[0].accepted == 1  # passed the hurdle in training
    assert all(g.finished for g in gens)
    # at most maxNetworks networks per side stay in the pool, and the best is kept
    for side in Side:
        nets = [p for p in r.players(side) if p.kind == "network"]
        assert len(nets) <= 1 and r.best(side) is not None


# ---------- fixtures and stand-ins ----------

BOT_SPECS = {(side, make(side, n).name): n for side in Side for n in names(side)}


@pytest.fixture(autouse=True)
def tensorBoardInTmp(tmp_path, monkeypatch):
    """League runs write their TensorBoard scalars under tmp_path, never training/logs/tb."""
    monkeypatch.setattr(train, "TB_LOGS", tmp_path / "tb")


def specOf(policy) -> str:
    """The registry spec a policy was made from: a checkpoint path or a bot name."""
    if hasattr(policy, "path"):
        return str(policy.path)
    return BOT_SPECS[(policy.side, policy.name)]


def generationOf(spec: str) -> Optional[int]:
    """The generation whose fake training produced this checkpoint (None: not a candidate)."""
    m = re.search(r"-g(\d+)/best\.pt$", spec)
    return int(m.group(1)) if m else None


class FakeMatches:
    """Stands in for matches.play: Jack's share of the games is scripted from the two specs."""

    def __init__(self, score=lambda jack, police: 0.5, failAt: Optional[Callable] = None):
        self.score, self.failAt, self.calls = score, failAt, []

    def __call__(self, jack, police, games, seed):
        j, p = specOf(jack), specOf(police)
        if self.failAt and self.failAt(j, p, len(self.calls)):
            raise RuntimeError("match crashed")
        self.calls.append((j, p))
        wins = round(games * self.score(j, p))
        return MatchResult(games, wins, games - wins)


def byStrength(strength: Callable[[str], float]):
    """A score from hidden strengths: Jack's Elo expectation against the police."""
    return lambda j, p: ratings.expected(strength(j), strength(p))


class FakeTrainer:
    """Stands in for train.run: the candidate is a copy of the parent, with a chosen mix win rate."""

    def __init__(self, root: Path, rate=0.0, failAt=(), randomRate=0.0):
        self.root, self.rate, self.failAt, self.calls = root, rate, set(failAt), []
        self.randomRate = randomRate  # what a random learner scores against the mix

    def __call__(self, args, mix, runPrefix):
        gen = int(runPrefix.rsplit("-g", 1)[1])
        self.calls.append(SimpleNamespace(args=args, mix=mix, runPrefix=runPrefix, gen=gen))
        if gen in self.failAt:
            raise RuntimeError("training crashed")
        path = self.root / runPrefix / "best.pt"
        path.parent.mkdir(parents=True)
        shutil.copyfile(args.init, path)
        rate = self.rate(gen) if callable(self.rate) else self.rate
        passAt = args.pass_at if args.pass_at is not None else self.randomRate + args.target  # as train.run
        return TrainResult(runPrefix, path, path, rate, self.randomRate, passAt)


def snapshot(players):
    """Players' fields as plain values (ORM objects are live and per session)."""
    return [(p.id, p.side, p.kind, p.name, p.path, p.parentId, p.rating, p.games, p.active) for p in players]


def newLeague(tmp_path, monkeypatch, score=lambda j, p: 0.5, rate=0.0, name="test-league", failAt=(),
              playFailAt=None, randomRate=0.0, **config) -> League:
    """A league in tmp_path with scripted matches and training; its log lines in `.lines`."""
    play = FakeMatches(score, playFailAt)
    monkeypatch.setattr(matches, "play", play)
    lines = []
    trainer = FakeTrainer(tmp_path / "runs", rate, failAt, randomRate)
    config.setdefault("evalGames", 10)
    lg = League(LeagueConfig(name=name, dir=tmp_path / "league", **config), trainer=trainer, log=lines.append)
    lg.play, lg.fakeTrainer, lg.lines = play, trainer, lines
    return lg


def matchRows(r: Registry, after: int = 0):
    return r.matches(after)


def replayElo(rows, start: dict) -> dict:
    """Ratings after replaying recorded matches in order, from `start` (default ratings.START)."""
    rating = dict(start)
    for m in rows:
        j, p = rating.get(m.jackId, ratings.START), rating.get(m.policeId, ratings.START)
        rating[m.jackId], rating[m.policeId] = ratings.update(j, p, m.jackWins / m.games)
    return rating


def network(r: Registry, side: Side):
    return [p for p in r.players(side) if p.kind == "network"]


# ---------- 1. ratings ----------

@pytest.mark.parametrize("a, b", [(1000, 1000), (1200, 1000), (850, 1430), (0, 2400)])
def test_elo_expected_is_symmetric(a, b):
    assert ratings.expected(a, b) + ratings.expected(b, a) == pytest.approx(1.0)
    assert ratings.expected(a, b) == pytest.approx(0.5) if a == b else (ratings.expected(a, b) > 0.5) == (a > b)


def test_elo_expected_has_the_400_point_scale():
    assert ratings.expected(1400, 1000) == pytest.approx(10 / 11)
    assert ratings.expected(1000, 1400) == pytest.approx(1 / 11)


@pytest.mark.parametrize("j, p, score", [(1000, 1000, 1.0), (1000, 1000, 0.0), (1300, 1000, 0.25), (900, 1500, 0.6)])
def test_elo_update_is_zero_sum_and_moves_toward_the_result(j, p, score):
    nj, np_ = ratings.update(j, p, score)
    assert nj + np_ == pytest.approx(j + p)
    assert (nj > j) == (score > ratings.expected(j, p))


def test_elo_update_does_nothing_at_the_expected_score():
    for j, p in [(1000, 1000), (1200, 1000), (700, 1100)]:
        assert ratings.update(j, p, ratings.expected(j, p)) == pytest.approx((j, p))


def test_elo_update_scales_with_k():
    d32 = ratings.update(1000, 1100, 1.0)[0] - 1000
    d64 = ratings.update(1000, 1100, 1.0, k=64)[0] - 1000
    assert d64 == pytest.approx(2 * d32)
    assert d32 == pytest.approx(ratings.K * (1 - ratings.expected(1000, 1100)))
    assert ratings.update(1000, 1100, 1.0, k=0) == (1000, 1100)


def test_win_chance_is_elo_from_either_side():
    assert ratings.winChance(1000, 1000) == pytest.approx(0.5)
    assert ratings.winChance(1400, 1000) == pytest.approx(10 / 11)
    assert ratings.winChance(1234, 987) + ratings.winChance(987, 1234) == pytest.approx(1.0)
    assert ratings.winChance(1234, 987) == pytest.approx(ratings.expected(1234, 987))


@pytest.mark.parametrize("oldShare", [0.0, 0.2, 0.5, 1.0])
@pytest.mark.parametrize("opponents", [[1000], [800, 1200], [700, 1000, 1000, 1500], [2000, 1900, 300]])
def test_opponent_weights_sum_to_one_and_keep_everyone(opponents, oldShare):
    w = ratings.opponentWeights(1000, opponents, oldShare)
    assert len(w) == len(opponents) and sum(w) == pytest.approx(1.0)
    assert all(x >= oldShare / len(opponents) - 1e-12 for x in w)


def test_opponent_weights_grow_with_opponent_strength():
    opponents = [600, 900, 1000, 1100, 1600]
    for oldShare in (0.0, 0.2, 0.9):
        w = ratings.opponentWeights(1000, opponents, oldShare)
        assert all(a < b for a, b in zip(w, w[1:]))
    w = ratings.opponentWeights(1000, [1000, 1000, 1000])
    assert w == pytest.approx([1 / 3] * 3)  # equals: uniform


def test_opponent_weights_without_old_share_are_pure_pfsp():
    opponents = [800, 1000, 1300]
    hard = [(1 - ratings.winChance(1100, r)) ** 2 for r in opponents]
    assert ratings.opponentWeights(1100, opponents, oldShare=0.0) == pytest.approx([h / sum(hard) for h in hard])


def test_opponent_weights_with_full_old_share_are_uniform():
    assert ratings.opponentWeights(1100, [500, 1000, 1700, 2500], oldShare=1.0) == pytest.approx([0.25] * 4)


def test_opponent_weights_of_one_or_no_opponent():
    assert ratings.opponentWeights(1000, [3000]) == pytest.approx([1.0])
    assert ratings.opponentWeights(1000, [3000], oldShare=0.0) == pytest.approx([1.0])
    assert ratings.opponentWeights(1000, []) == []


def test_opponent_weights_sum_to_one_against_hopeless_opponents():
    assert sum(ratings.opponentWeights(10_000, [0, 0], oldShare=0.2)) == pytest.approx(1.0)


# ---------- 2. registry ----------

def test_registry_players_are_unique_per_side(tmp_path):
    r = Registry(tmp_path / "league.sqlite")
    r.addPlayer(Side.jack, "bot", "random", 1000)
    r.addPlayer(Side.police, "bot", "random", 1000)  # the same name on the other side
    with pytest.raises(IntegrityError):
        r.addPlayer(Side.jack, "network", "random", 900, path="x.pt")
    assert [p.name for p in r.players(activeOnly=False)] == ["random", "random"]
    r.addPlayer(Side.jack, "bot", "evasive", 1000)  # still usable after the failed insert
    assert len(r.players(Side.jack)) == 2


def test_registry_adds_and_gets_players(tmp_path):
    r = Registry(tmp_path / "league.sqlite")
    bot = r.addPlayer(Side.jack, "bot", "evasive", 1010)
    net = r.addPlayer("police", "network", "run-1", 990.5, path="run-1/best.pt", parent=None)
    child = r.addPlayer(Side.police, "network", "run-2", 990.5, path="run-2/best.pt", parent=net.id)
    assert bot == r.player(bot.id) and bot.side == Side.jack and bot.kind == "bot"
    assert (bot.games, bot.active, bot.path, bot.parentId) == (0, True, None, None)
    assert net.side == Side.police and net.rating == 990.5 and child.parentId == net.id
    assert bot.spec == "evasive" and child.spec == "run-2/best.pt"
    assert [p.id for p in r.players()] == [bot.id, net.id, child.id]
    assert [p.id for p in r.players(Side.police)] == [net.id, child.id]


def test_registry_best_is_the_top_active_network_with_ties_to_the_oldest(tmp_path):
    r = Registry(tmp_path / "league.sqlite")
    assert r.best(Side.jack) is None
    r.addPlayer(Side.jack, "bot", "evasive", 2000)  # bots never count
    assert r.best(Side.jack) is None and r.best(Side.jack, kind="bot").name == "evasive"
    a = r.addPlayer(Side.jack, "network", "a", 1100, path="a.pt")
    b = r.addPlayer(Side.jack, "network", "b", 1100, path="b.pt")
    top = r.addPlayer(Side.jack, "network", "top", 1500, path="top.pt")
    r.addPlayer(Side.police, "network", "police", 9000, path="p.pt")  # the other side
    assert r.best(Side.jack).id == top.id
    r.retire(top.id)
    assert r.best(Side.jack).id == a.id  # a tie: the older one
    r.setRating(b.id, 1100.001)
    assert r.best(Side.jack).id == b.id


def test_registry_set_rating_accumulates_games_and_retire_deactivates(tmp_path):
    r = Registry(tmp_path / "league.sqlite")
    p = r.addPlayer(Side.police, "bot", "heuristic", 1000)
    r.setRating(p.id, 1016)
    r.setRating(p.id, 1008.5, addGames=20)
    r.setRating(p.id, 990, addGames=5)
    assert (r.player(p.id).rating, r.player(p.id).games) == (990, 25)
    r.retire(p.id)
    assert not r.player(p.id).active and r.players(Side.police) == []
    assert [q.id for q in r.players(Side.police, activeOnly=False)] == [p.id]


def test_registry_records_matches(tmp_path):
    r = Registry(tmp_path / "league.sqlite")
    j = r.addPlayer(Side.jack, "bot", "evasive", 1000)
    p = r.addPlayer(Side.police, "bot", "heuristic", 1000)
    assert r.matchCount() == 0
    r.addMatch(j.id, p.id, games=10, jackWins=7, arrests=2, seed=123)
    r.addMatch(j.id, p.id, games=4, jackWins=0, arrests=4, seed=124)
    assert r.matchCount() == 2
    rows = matchRows(r)
    assert [(m.jackId, m.policeId, m.games, m.jackWins, m.arrests, m.seed) for m in rows] == [
        (j.id, p.id, 10, 7, 2, 123), (j.id, p.id, 4, 0, 4, 124)]


def test_registry_generations_start_finish_and_abandon(tmp_path):
    r = Registry(tmp_path / "league.sqlite")
    assert r.lastLearnerSide() is None and r.generations() == [] and r.abandonUnfinished() == 0
    j = r.addPlayer(Side.jack, "network", "j", 1000, path="j.pt")
    p = r.addPlayer(Side.police, "network", "p", 1000, path="p.pt")
    g1 = r.startGeneration(Side.jack, j.id)
    assert r.lastLearnerSide() is None  # only completed generations count
    row = r.generations()[0]
    assert (row.id, row.side, row.parentId, row.finished, row.accepted) == (g1, "jack", j.id, None, None)
    c = r.addPlayer(Side.jack, "network", "c", 1000, path="c.pt", parent=j.id)
    r.finishGeneration(g1, "run-1", 0.6, 0.2, c.id, True)
    assert r.lastLearnerSide() == Side.jack
    g2 = r.startGeneration(Side.police, p.id)
    g3 = r.startGeneration(Side.jack, j.id)
    assert (g1, g2, g3) == (1, 2, 3) and r.lastLearnerSide() == Side.jack
    assert r.abandonUnfinished() == 2 and r.abandonUnfinished() == 0
    rows = r.generations()
    assert (rows[0].run, rows[0].trainRate, rows[0].candidateId, rows[0].accepted) == ("run-1", 0.6, c.id, 1)
    assert all(g.finished for g in rows)
    assert [g.accepted for g in rows] == [1, 0, 0] and rows[1].candidateId is None


def test_registry_persists_across_reopening(tmp_path):
    path = tmp_path / "sub" / "league.sqlite"
    r = Registry(path)
    j = r.addPlayer(Side.jack, "network", "j", 1000, path="j.pt")
    p = r.addPlayer(Side.police, "bot", "random", 1000)
    r.setRating(j.id, 1050, addGames=10)
    r.retire(p.id)
    r.addMatch(j.id, p.id, 10, 6, 1, 7)
    r.finishGeneration(r.startGeneration(Side.jack, j.id), "run", 0.3, 0.1, None, False)
    r.startGeneration(Side.police, j.id)
    r.close()
    r = Registry(path)
    assert r.player(j.id).rating == 1050 and r.player(j.id).games == 10
    assert not r.player(p.id).active and r.matchCount() == 1
    assert [g.finished is None for g in r.generations()] == [False, True]
    assert r.lastLearnerSide() == Side.jack  # the unfinished police generation doesn't count


# ---------- 3. bootstrap ----------

def test_bootstrap_adds_every_bot_and_a_plain_network_per_side(tmp_path, monkeypatch):
    lg = newLeague(tmp_path, monkeypatch)
    lg.bootstrap()
    r = lg.registry
    for side in Side:
        players = r.players(side)
        assert sorted(p.name for p in players if p.kind == "bot") == names(side)
        nets = network(r, side)
        assert [n.name for n in nets] == [f"plain-{side.value}"] and r.best(side).id == nets[0].id
        assert Path(nets[0].path).is_file()
        assert make(side, nets[0].spec).side == side
        with pytest.raises(ValueError, match=f"plays {side.value}"):
            make(side.opponent, nets[0].spec)


def test_bootstrap_round_robin_plays_every_pair_once(tmp_path, monkeypatch):
    lg = newLeague(tmp_path, monkeypatch, evalGames=6)
    lg.bootstrap()
    r = lg.registry
    jacks, police = r.players(Side.jack), r.players(Side.police)
    assert len(lg.play.calls) == r.matchCount() == len(jacks) * len(police)
    assert sorted(lg.play.calls) == sorted((j.spec, p.spec) for j in jacks for p in police)
    rows = matchRows(r)
    assert len({(m.jackId, m.policeId) for m in rows}) == len(rows)
    assert len({m.seed for m in rows}) == len(rows)
    for j in jacks:
        assert j.games == 6 * len(police)
    for p in police:
        assert p.games == 6 * len(jacks)


def test_bootstrap_ratings_follow_the_results(tmp_path, monkeypatch):
    lg = newLeague(tmp_path, monkeypatch, score=lambda j, p: 1.0 if j == "evasive" else 0.0)
    lg.bootstrap()
    r = lg.registry
    jacks = {p.name: p for p in r.players(Side.jack)}
    assert jacks["evasive"].rating > ratings.START
    assert all(p.rating < ratings.START for n, p in jacks.items() if n != "evasive")
    assert all(p.rating > ratings.START for p in r.players(Side.police))  # beat 4 of the 5 Jacks
    replayed = replayElo(matchRows(r), {})
    for p in r.players():
        assert p.rating == pytest.approx(replayed[p.id])


def test_bootstrap_twice_does_nothing(tmp_path, monkeypatch):
    lg = newLeague(tmp_path, monkeypatch, score=lambda j, p: 0.7)
    lg.bootstrap()
    before = snapshot(lg.registry.players(activeOnly=False))
    lg.bootstrap()
    again = League(lg.config, trainer=lg.trainer, log=lg.lines.append)
    again.bootstrap()
    assert snapshot(again.registry.players(activeOnly=False)) == before
    pairs = len(again.registry.players(Side.jack)) * len(again.registry.players(Side.police))
    assert again.registry.matchCount() == len(lg.play.calls) == pairs


# ---------- 4. generation: learner, parent, opponent mix, training args ----------

def test_learner_sides_alternate_starting_with_jack(tmp_path, monkeypatch):
    lg = newLeague(tmp_path, monkeypatch, rate=0.0)
    lg.run(generations=3)
    lg.run(generations=2)
    sides = [g.side for g in lg.registry.generations()]
    assert sides == ["jack", "police", "jack", "police", "jack"]
    assert [c.args.side for c in lg.fakeTrainer.calls] == sides
    assert [c.mix.side.value for c in lg.fakeTrainer.calls] == ["police", "jack", "police", "jack", "police"]


def test_parent_is_the_sides_best_active_network(tmp_path, monkeypatch):
    lg = newLeague(tmp_path, monkeypatch)
    lg.bootstrap()
    r = lg.registry
    plain = r.best(Side.jack)
    strongPath, retiredPath = tmp_path / "strong.pt", tmp_path / "retired.pt"
    shutil.copyfile(plain.path, strongPath)
    shutil.copyfile(plain.path, retiredPath)
    strong = r.addPlayer(Side.jack, "network", "strong", 1500, path=str(strongPath))
    r.retire(r.addPlayer(Side.jack, "network", "retired", 3000, path=str(retiredPath)).id)
    r.setRating(next(p for p in r.players(Side.jack) if p.kind == "bot").id, 2500)  # never a parent
    lg.run(generations=1)
    call = lg.fakeTrainer.calls[0]
    assert call.args.init == str(strongPath)
    gen = r.generations()[0]
    assert gen.parentId == strong.id and r.player(gen.candidateId).parentId == strong.id


def test_opponent_mix_is_the_other_sides_active_pool_weighted_by_pfsp(tmp_path, monkeypatch):
    lg = newLeague(tmp_path, monkeypatch, oldShare=0.3)
    lg.bootstrap()
    r = lg.registry
    plainPolice = r.best(Side.police)
    gone = tmp_path / "gone.pt"
    shutil.copyfile(plainPolice.path, gone)
    r.retire(r.addPlayer(Side.police, "network", "gone", 2000, path=str(gone)).id)
    extra = tmp_path / "extra.pt"
    shutil.copyfile(plainPolice.path, extra)
    r.addPlayer(Side.police, "network", "extra", 1000, path=str(extra))
    retiredBot = next(p for p in r.players(Side.police) if p.name == "random")
    r.retire(retiredBot.id)
    for p, rating in zip(r.players(Side.police), [1300, 950, 1100]):
        r.setRating(p.id, rating)
    pool = r.players(Side.police)
    poolSpecs, poolRatings = [p.spec for p in pool], [p.rating for p in pool]
    parentRating = r.best(Side.jack).rating  # before the generation's matches move it
    lg.run(generations=1)
    mix = lg.fakeTrainer.calls[0].mix
    assert mix.side == Side.police
    assert [specOf(m) for m in mix.members] == poolSpecs == ["heuristic", plainPolice.path, str(extra)]
    expected = ratings.opponentWeights(parentRating, poolRatings, 0.3)
    assert mix.weights == pytest.approx(expected)
    assert mix.weights[0] > mix.weights[2] > mix.weights[1]  # the strongest comes up most
    assert any("heuristic" in line and f"{expected[0]:.0%}" in line for line in lg.lines)


def test_trainer_gets_the_league_training_args(tmp_path, monkeypatch):
    lg = newLeague(tmp_path, monkeypatch, name="test-args", budget=3000, epoch=5000, envs=3, trainEval=4,
                   hurdleGain=0.6, seed=40)
    lg.run(generations=2)
    for gen, call in enumerate(lg.fakeTrainer.calls, start=1):
        a = call.args
        assert a.side == ("jack" if gen == 1 else "police") and a.episode == "game"
        assert a.opponent == "league-mix" and a.pass_at is None and a.target == 0.6  # relative to a random learner
        assert a.decisions == 3000 and a.epoch == 3000  # min(epoch, budget)
        assert a.envs == 3 and a.eval_episodes == 4 and a.seed == 40 + gen
        assert call.runPrefix == f"league-test-args-g{gen}"
        assert a.init == lg.registry.player(lg.registry.generations()[gen - 1].parentId).path
    lg = newLeague(tmp_path / "b", monkeypatch, budget=3000, epoch=1000)
    lg.run(generations=1)
    assert lg.fakeTrainer.calls[0].args.epoch == 1000


# ---------- 5. hurdle and margin ----------

def candidateWins(won: bool):
    """Candidates win every game they play; or lose every one."""
    def score(j, p):
        if generationOf(j) is not None:
            return 1.0 if won else 0.0
        if generationOf(p) is not None:
            return 0.0 if won else 1.0
        return 0.5
    return score


def test_accepted_by_training_rate_despite_a_lower_rating(tmp_path, monkeypatch):
    lg = newLeague(tmp_path, monkeypatch, score=candidateWins(False), rate=0.55, hurdleGain=0.55)
    lg.run(generations=1)
    r, gen = lg.registry, lg.registry.generations()[0]
    cand, parent = r.player(gen.candidateId), r.player(gen.parentId)
    assert cand.rating < parent.rating and cand.active and gen.accepted == 1
    assert r.best(Side.jack).id == parent.id  # accepted, but not the best
    assert any("ACCEPTED" in line for line in lg.lines)


def test_accepted_by_rating_despite_a_low_training_rate(tmp_path, monkeypatch):
    lg = newLeague(tmp_path, monkeypatch, score=candidateWins(True), rate=0.1, hurdleGain=0.55)
    lg.run(generations=1)
    r, gen = lg.registry, lg.registry.generations()[0]
    cand, parent = r.player(gen.candidateId), r.player(gen.parentId)
    assert cand.rating > parent.rating and cand.active and gen.accepted == 1
    assert r.best(Side.jack).id == cand.id


def test_rejected_candidates_are_retired_and_recorded(tmp_path, monkeypatch):
    lg = newLeague(tmp_path, monkeypatch, name="test-reject", score=candidateWins(False), rate=0.3, hurdleGain=0.55)
    lg.bootstrap()
    bestBefore = lg.registry.best(Side.jack)
    lg.run(generations=1)
    r, gen = lg.registry, lg.registry.generations()[0]
    cand = r.player(gen.candidateId)
    assert not cand.active and gen.accepted == 0 and gen.finished
    assert (gen.run, gen.trainRate, gen.randomRate, gen.side) == ("league-test-reject-g1", 0.3, 0.0, "jack")
    assert cand.name == gen.run and cand.path == str(tmp_path / "runs" / gen.run / "best.pt")
    assert r.best(Side.jack).id == bestBefore.id
    assert cand.id not in [p.id for p in r.players(Side.jack)]


def test_rating_must_clear_the_margin(tmp_path, monkeypatch):
    lg = newLeague(tmp_path, monkeypatch, score=candidateWins(True), rate=0.0, margin=1000)
    lg.run(generations=1)
    r, gen = lg.registry, lg.registry.generations()[0]
    assert r.player(gen.candidateId).rating > r.player(gen.parentId).rating
    assert gen.accepted == 0 and not r.player(gen.candidateId).active


def test_an_even_candidate_is_rejected_without_a_margin(tmp_path, monkeypatch):
    """Even results: the candidate keeps its parent's rating, which is not *above* it."""
    lg = newLeague(tmp_path, monkeypatch, score=lambda j, p: 0.5, rate=0.0)
    lg.run(generations=1)
    gen = lg.registry.generations()[0]
    assert lg.registry.player(gen.candidateId).rating == lg.registry.player(gen.parentId).rating
    assert gen.accepted == 0


def test_the_hurdle_is_relative_to_a_random_learner(tmp_path, monkeypatch):
    """Against a weak mix a random learner already wins a lot: beating a fixed bar
    proves nothing, so the candidate must beat the random learner's rate by hurdleGain."""
    lg = newLeague(tmp_path, monkeypatch, score=candidateWins(False), randomRate=0.6, hurdleGain=0.1,
                   rate=lambda g: [0.65, 0.72][g - 1])
    lg.run(generations=2)
    gens = lg.registry.generations()
    assert [g.accepted for g in gens] == [0, 1]  # 65% < 60% + 10%; 72% >= 70%
    assert [g.randomRate for g in gens] == [0.6, 0.6]
    assert any("random 60%, pass at 70%" in line for line in lg.lines)


def test_the_hurdle_is_inclusive(tmp_path, monkeypatch):
    lg = newLeague(tmp_path, monkeypatch, score=candidateWins(False), rate=lambda g: [0.5, 0.4999][g - 1],
                   hurdleGain=0.5)
    lg.run(generations=2)
    assert [g.accepted for g in lg.registry.generations()] == [1, 0]


# ---------- 6. ratings after a generation ----------

@pytest.mark.parametrize("side", [Side.jack, Side.police])
def test_candidate_starts_at_its_parents_rating_and_plays_every_opponent_once(tmp_path, monkeypatch, side):
    strength = {"evasive": 150, "heuristic": 100, "wander": -80}
    lg = newLeague(tmp_path, monkeypatch, score=byStrength(lambda s: strength.get(s, 40 if generationOf(s) else 0)),
                   rate=1.0, evalGames=20)
    if side == Side.police:
        lg.run(generations=1)
    lg.bootstrap()
    r = lg.registry
    before = {p.id: (p.rating, p.games) for p in r.players(activeOnly=False)}  # values, not live objects
    parentRating = r.best(side).rating
    opponents = [p.id for p in r.players(side.opponent)]
    seen = len(matchRows(r))
    lg.run(generations=1)
    gen = r.generations()[-1]
    cand = r.player(gen.candidateId)
    rows = matchRows(r, after=seen)
    mine, theirs = ("jackId", "policeId") if side == Side.jack else ("policeId", "jackId")
    assert all(getattr(m, mine) == cand.id for m in rows)
    assert sorted(getattr(m, theirs) for m in rows) == opponents
    replayed = replayElo(rows, {**{i: rating for i, (rating, _) in before.items()}, cand.id: parentRating})
    assert cand.rating == pytest.approx(replayed[cand.id]) and cand.rating != parentRating
    assert cand.games == 20 * len(opponents)
    for o in opponents:
        now = r.player(o)
        assert now.rating == pytest.approx(replayed[o]) and now.rating != before[o][0]
        assert now.games == before[o][1] + 20
    for p in r.players(side):
        if p.id != cand.id:
            assert (p.rating, p.games) == before[p.id]  # didn't play


# ---------- 7. pruning ----------

def test_pruning_drops_the_lowest_rated_networks(tmp_path, monkeypatch):
    strength = {1: 200, 2: 0, 3: -100, 4: 300, 5: 400, 6: -300, 7: 50, 8: 120}
    lg = newLeague(tmp_path, monkeypatch, rate=1.0, maxNetworks=2, evalGames=20,
                   score=byStrength(lambda s: strength.get(generationOf(s), 0)))
    lg.bootstrap()
    r = lg.registry
    bots = {p.id for p in r.players() if p.kind == "bot"}
    pruned = {Side.jack: 0, Side.police: 0}
    for gen in range(1, 9):
        side = Side.jack if gen % 2 else Side.police
        active = {p.id for p in r.players(side)}
        lg.run(generations=1)
        nets = network(r, side)
        assert len(nets) <= 2 and r.best(side).id in [n.id for n in nets]
        assert bots <= {p.id for p in r.players()}
        gone = [r.player(i) for i in active if not r.player(i).active]
        pruned[side] += len(gone)
        if gone:
            assert max(p.rating for p in gone) <= min(n.rating for n in nets)
            assert all(p.kind == "network" for p in gone)
    assert pruned[Side.jack] >= 1 and pruned[Side.police] >= 1
    assert all(g.accepted for g in r.generations())


def test_pruning_never_drops_the_best_or_a_bot(tmp_path, monkeypatch):
    lg = newLeague(tmp_path, monkeypatch, rate=1.0, maxNetworks=0,
                   score=lambda j, p: 0.0 if p == "random" else (1.0 if j == "random" else 0.5))
    lg.run(generations=4)
    r = lg.registry
    for side in Side:
        nets = network(r, side)
        assert [n.id for n in nets] == [r.best(side).id]
        assert sorted(p.name for p in r.players(side) if p.kind == "bot") == names(side)


def test_pruning_only_touches_the_learners_side(tmp_path, monkeypatch):
    lg = newLeague(tmp_path, monkeypatch, score=candidateWins(True), rate=1.0, maxNetworks=1)
    lg.bootstrap()
    r = lg.registry
    extra = tmp_path / "extra.pt"
    shutil.copyfile(r.best(Side.police).path, extra)
    r.addPlayer(Side.police, "network", "extra", 500, path=str(extra))
    lg.run(generations=1)  # Jack learns: the police pool is left alone
    assert len(network(r, Side.jack)) == 1 and len(network(r, Side.police)) == 2
    lg.run(generations=1)  # the police learn: now theirs is pruned
    assert len(network(r, Side.police)) == 1 and r.best(Side.police).name == "league-test-league-g2"


def test_pruning_keeps_max_networks_when_ratings_tie(tmp_path, monkeypatch):
    lg = newLeague(tmp_path, monkeypatch, score=lambda j, p: 0.5, rate=1.0, maxNetworks=1)
    lg.run(generations=1)  # even results: the candidate keeps its parent's rating; accepted by the hurdle
    r = lg.registry
    assert r.generations()[0].accepted == 1
    assert len(network(r, Side.jack)) <= 1


# ---------- 8. resume ----------

def test_resume_rejects_a_generation_interrupted_in_training(tmp_path, monkeypatch):
    lg = newLeague(tmp_path, monkeypatch, rate=1.0, failAt={2})
    with pytest.raises(RuntimeError, match="training crashed"):
        lg.run(generations=3)
    lg.writer.close()
    r = lg.registry
    assert [(g.side, g.finished is None) for g in r.generations()] == [("jack", False), ("police", True)]
    players, played = r.players(activeOnly=False), r.matchCount()
    r.close()

    lg = newLeague(tmp_path, monkeypatch, rate=1.0)
    lg.run(generations=1)
    r = lg.registry
    gens = r.generations()
    assert any("resuming: 1 interrupted" in line for line in lg.lines)
    assert not any("bootstrap" in line for line in lg.lines)
    assert (gens[1].accepted, gens[1].candidateId) == (0, None) and gens[1].finished
    assert [g.side for g in gens] == ["jack", "police", "police"]  # the interrupted side goes again
    after = [(p.id, p.side, p.name) for p in r.players(activeOnly=False)]
    assert after == [(p.id, p.side, p.name) for p in players] + [(after[-1][0], Side.police, "league-test-league-g3")]
    assert r.matchCount() == played + len(r.players(Side.jack))
    assert lg.fakeTrainer.calls[0].runPrefix == "league-test-league-g3"


def test_resume_without_interruption_says_nothing(tmp_path, monkeypatch):
    lg = newLeague(tmp_path, monkeypatch)
    lg.run(generations=1)
    lg.run(generations=1)
    assert not any("resuming" in line for line in lg.lines)
    assert [g.side for g in lg.registry.generations()] == ["jack", "police"]


def test_resume_retires_the_candidate_of_an_interrupted_generation(tmp_path, monkeypatch):
    lg = newLeague(tmp_path, monkeypatch, rate=1.0,
                   playFailAt=lambda j, p, n: generationOf(j) == 1 and p == "random")
    with pytest.raises(RuntimeError, match="match crashed"):
        lg.run(generations=1)
    lg.writer.close()
    orphan = lg.registry.players(Side.jack)[-1]
    assert orphan.name == "league-test-league-g1"
    lg.registry.close()

    lg = newLeague(tmp_path, monkeypatch, rate=1.0)
    lg.run(generations=1)
    assert not lg.registry.player(orphan.id).active
    assert str(orphan.path) not in [specOf(m) for m in lg.fakeTrainer.calls[0].mix.members]


def test_resume_completes_an_interrupted_bootstrap(tmp_path, monkeypatch):
    lg = newLeague(tmp_path, monkeypatch, playFailAt=lambda j, p, n: n == 4)
    with pytest.raises(RuntimeError, match="match crashed"):
        lg.bootstrap()
    lg.registry.close()

    lg = newLeague(tmp_path, monkeypatch)
    lg.bootstrap()
    r = lg.registry
    assert r.matchCount() == len(r.players(Side.jack)) * len(r.players(Side.police))


# ---------- the loop's records ----------

def test_status_and_tensorboard_scalars(tmp_path, monkeypatch):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    lg = newLeague(tmp_path, monkeypatch, name="test-tb", score=candidateWins(True), rate=0.0)
    lg.run(generations=2)
    r = lg.registry
    text = standings(r)
    assert "2 generations (2 accepted)" in text and f"{r.matchCount()} matches" in text
    assert text.index("jack:") < text.index("police:") and r.best(Side.jack).path in text
    events = EventAccumulator(str(tmp_path / "tb" / "league-test-tb"))
    events.Reload()
    assert [e.value for e in events.Scalars("league/jack_accepted")] == [1.0]
    assert [e.step for e in events.Scalars("league/police_accepted")] == [2]
    best = events.Scalars("league/best_police_rating")
    assert best[-1].value == pytest.approx(r.best(Side.police).rating)
    assert events.Scalars("league/police_pool")[-1].value == len(r.players(Side.police))


# ---------- 9. PolicyMix ----------

class Fixed(Policy):
    """A policy that always plays one action and counts its episodes."""

    def __init__(self, side, action, readsBelief=False):
        super().__init__(side)
        self.action, self.readsBelief, self.episodes = action, readsBelief, 0

    def startEpisode(self, rng):
        self.episodes += 1

    def act(self, env, rng):
        return self.action


def test_policy_mix_draws_follow_the_weights():
    members = [Fixed(Side.jack, i) for i in range(3)]
    mix = PolicyMix(members, [2, 3, 5])
    rng, counts = random.Random(1), [0, 0, 0]
    for _ in range(2000):
        mix.startEpisode(rng)
        counts[mix.act(None, rng)] += 1
    assert [c / 2000 for c in counts] == pytest.approx([0.2, 0.3, 0.5], abs=0.035)
    assert [m.episodes for m in members] == counts  # only the drawn member starts an episode


def test_policy_mix_normalises_weights_and_never_draws_a_zero_weight():
    mix = PolicyMix([Fixed(Side.police, 0), Fixed(Side.police, 1)], [0, 7])
    assert mix.weights == [0.0, 1.0] and mix.name == "mix of 2"
    rng = random.Random(0)
    for _ in range(50):
        mix.startEpisode(rng)
        assert mix.act(None, rng) == 1
    assert sum(PolicyMix([Fixed(Side.jack, 0)] * 3, [0.1, 0.2, 0.3]).weights) == pytest.approx(1.0)


def test_policy_mix_is_reproducible_for_a_seed():
    def draws(seed):
        mix, rng = PolicyMix([Fixed(Side.jack, i) for i in range(4)], [1, 1, 1, 1]), random.Random(seed)
        out = []
        for _ in range(30):
            mix.startEpisode(rng)
            out.append(mix.act(None, rng))
        return out

    assert draws(3) == draws(3) and draws(3) != draws(4)


def test_policy_mix_rejects_bad_members():
    with pytest.raises(ValueError, match="one side"):
        PolicyMix([Fixed(Side.jack, 0), Fixed(Side.police, 0)], [1, 1])
    with pytest.raises(ValueError):
        PolicyMix([], [])
    with pytest.raises(ValueError):
        PolicyMix([Fixed(Side.jack, 0)], [1, 2])


def test_policy_mix_reads_the_belief_iff_a_member_does(tmp_path):
    assert not PolicyMix([make(Side.police, "random")], [1]).readsBelief
    assert PolicyMix([make(Side.police, "random"), make(Side.police, "heuristic")], [9, 1]).readsBelief
    assert not PolicyMix([make(Side.jack, n) for n in names(Side.jack)], [1] * len(names(Side.jack))).readsBelief
    lg = League(LeagueConfig(name="test-mix", dir=tmp_path), trainer=None, log=lambda line: None)
    police = make(Side.police, str(lg._plainNetwork(Side.police)))
    jack = make(Side.jack, str(lg._plainNetwork(Side.jack)))
    assert PolicyMix([make(Side.police, "random"), police], [1, 1]).readsBelief
    assert not PolicyMix([make(Side.jack, "random"), jack], [1, 1]).readsBelief


def test_policy_mix_plays_real_games_and_pickles(tmp_path):
    lg = League(LeagueConfig(name="test-mix", dir=tmp_path), trainer=None, log=lambda line: None)
    net = make(Side.police, str(lg._plainNetwork(Side.police)))
    mix = PolicyMix([make(Side.police, "heuristic"), net], [1, 1])
    copy = pickle.loads(pickle.dumps(mix))
    assert copy.weights == mix.weights and [m.name for m in copy.members] == [m.name for m in mix.members]
    assert copy.readsBelief and copy.side == Side.police
    res = matches.play(make(Side.jack, "shortest_path"), copy, games=2, seed=5)
    assert res.games == 2


def test_checkpoint_paths_inside_server_are_recorded_relative(tmp_path):
    from training.league.paths import SERVER, portable

    inside = SERVER / "training" / "checkpoints" / "run" / "best.pt"
    assert portable(inside) == "training/checkpoints/run/best.pt"
    assert portable(tmp_path / "x.pt") == str(tmp_path / "x.pt")  # outside server/: unchanged
