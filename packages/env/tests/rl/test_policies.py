"""Policies (env/rl/policies): the interface, the scripted ones, making them by name."""

import random

import numpy as np
import pytest

from whitechapel.core.observation_keys import EPISODE_END
from whitechapel.core.policy import Policy as AnyPolicy
from whitechapel.core.policy_registry import POLICIES
from whitechapel.core.scripted_policy import ScriptedPolicy
from whitechapel.env.components.graph.board_loader import loadBoard
from whitechapel.env.components.track.belief.belief_settings import BeliefSettings
from whitechapel.env.rl.env import WhitechapelEnv
from whitechapel.env.rl.episode import Episode
from whitechapel.env.rl.game_facts import jackSpot
from whitechapel.env.rl.outcome import Outcome
from whitechapel.env.rl.police_action_kind import PoliceActionKind
from whitechapel.env.rl.policies.police.heuristic import HeuristicPolice
from whitechapel.env.rl.reads import BELIEF
from whitechapel.env.rl.side import Side
from whitechapel.env.rl.whole_game import playWholeGame


def makePolicy(side: Side, name: str) -> AnyPolicy:
    return POLICIES.make(side, name)


def play(jack, police, seed, onJackTurn=None, env: WhitechapelEnv | None = None) -> WhitechapelEnv:
    """A game between two policies in `env` (one night, by default; the env refuses
    an illegal action); the env at its end."""
    env = env or WhitechapelEnv(Episode.night)

    def onTurn(env, side):
        if side == Side.jack and onJackTurn:
            onJackTurn(env)

    playWholeGame(env, jack, police, seed, onTurn)
    return env


@pytest.mark.parametrize("side,name", [(s, n) for s in Side for n in POLICIES.names(s)])
def test_every_policy_implements_the_interface_and_plays_legal_whole_games(side, name):
    policy = makePolicy(side, name)
    assert isinstance(policy, ScriptedPolicy) and policy.side == side
    other = side.opponent
    for seed in range(3):
        mine, theirs = makePolicy(side, name), makePolicy(other, "random")
        jack, police = (mine, theirs) if side == Side.jack else (theirs, mine)
        env = play(jack, police, seed, env=WhitechapelEnv(Episode.game))
        assert env.infos[Side.jack][EPISODE_END].winner in (Side.jack, Side.police)


def test_unknown_policy_names_the_choices():
    with pytest.raises(ValueError, match="shortest_path"):
        makePolicy(Side.jack, "nope")


def test_only_policies_that_read_the_belief_say_so():
    assert makePolicy(Side.police, "heuristic").reads == {BELIEF}
    others = [(s, n) for s in Side for n in POLICIES.names(s) if (s, n) != (Side.police, "heuristic")]
    assert not any(makePolicy(s, n).reads for s, n in others)


def test_shortest_path_jack_never_moves_away_from_home():
    gaps = []

    def check(env):
        trackingFacade = env.game.trackingFacade
        gaps.append(loadBoard().spotDistances[trackingFacade.jackLocation().idx, trackingFacade.hideout().idx])

    for seed in range(5):
        gaps.clear()
        play(makePolicy(Side.jack, "shortest_path"), makePolicy(Side.police, "random"), seed, onJackTurn=check)
        # police may block the way, but with no police in reach he gets closer
        assert gaps[-1] <= gaps[0]


@pytest.mark.slow
def test_scripted_jacks_beat_random_jack():
    wins = {}
    for name in ("random", "shortest_path"):
        envs = [play(makePolicy(Side.jack, name), makePolicy(Side.police, "random"), s) for s in range(20)]
        wins[name] = np.mean([e.infos[Side.jack][EPISODE_END].winner == Side.jack for e in envs])
    assert wins["shortest_path"] > wins["random"] + 0.3


def beliefLogScore(wanderMix, games=30):
    """Mean log belief at Jack's real spot on his turns (higher is better)."""
    scores = []

    def check(env):
        trackingFacade = env.game.trackingFacade
        if trackingFacade.belief.locationBelief().any() and trackingFacade.pawnPosition() > 0:
            scores.append(np.log(trackingFacade.belief.locationBelief()[trackingFacade.jackLocation().idx]))

    settings = BeliefSettings(wanderMix=wanderMix)
    for seed in range(games):
        play(
            makePolicy(Side.jack, "wander"),
            makePolicy(Side.police, "random"),
            seed,
            onJackTurn=check,
            env=WhitechapelEnv(Episode.night, belief=settings),
        )
    return float(np.mean(scores))


@pytest.mark.slow
def test_belief_follows_a_wandering_jack():
    # B4: a Jack who hides where he's going (wanders, then heads home late) must
    # keep real probability on his true spot. A move model that assumes he always
    # heads home (wanderMix=0) scores clearly worse here.
    assert beliefLogScore(0.3) > beliefLogScore(0.0) + 0.15


def test_visited_share_is_the_share_of_particles_through_each_spot():
    env = WhitechapelEnv(Episode.night)
    env.reset(seed=6)
    rng = random.Random(6)
    for _ in range(40):
        env.step(rng.choice(env.legalActions()))
    share = env.game.trackingFacade.belief.visitedShare()
    assert share.shape == (env.encoding.board.spotCount,) and share.min() >= 0 and share.max() <= 1
    for loc in env.game.trackingFacade.publicRecord.crimeScenesTonight:
        assert share[loc.idx] == 1  # every imaginary Jack started there


def test_evasive_jack_keeps_his_hideout_reachable():
    dist = None

    def check(env):
        nonlocal dist
        trackingFacade, enc = env.game.trackingFacade, env.encoding
        dist = dist if dist is not None else loadBoard().spotDistances
        legal = [a for a in env.legalActions() if enc.jack.isMove(a)]
        a = makePolicy(Side.jack, "evasive").act(env, random.Random(0))
        if not enc.jack.isMove(a) or not legal:
            return
        left = trackingFacade.movesLeft() - 1
        home = trackingFacade.hideout().idx
        if any(dist[enc.jack.moveSpot(b), home] <= left for b in legal):
            assert dist[enc.jack.moveSpot(a), home] <= left

    for seed in range(5):
        play(makePolicy(Side.jack, "evasive"), makePolicy(Side.police, "random"), seed, onJackTurn=check)


@pytest.mark.slow
def test_heuristic_police_catch_more_than_random_police():
    def arrests(police):
        envs = [
            play(
                makePolicy(Side.jack, "shortest_path"),
                makePolicy(Side.police, police),
                300 + s,
                env=WhitechapelEnv(Episode.game),
            )
            for s in range(20)
        ]
        return np.mean([e.infos[Side.jack]["outcome"] == Outcome.JACK_ARRESTED for e in envs])

    # whole games: the heuristic police's hideout belief narrows night after night
    assert arrests("heuristic") > arrests("random") + 0.3


# ---------- the cheating police: a benchmark, never a player ----------


def test_every_scripted_policy_registers_by_side_and_name():
    assert POLICIES.names(Side.jack) == ["evasive", "random", "shortest_path", "wander"]
    assert POLICIES.names(Side.police) == ["cheater", "heuristic", "random"]
    with pytest.raises(ValueError, match="already registered"):
        POLICIES.register(Side.police, "heuristic")(HeuristicPolice)  # a name answers to one policy


def test_the_cheater_plays_legal_whole_games_and_never_arrests_an_empty_spot():
    arrests = []

    def checkArrests(env, side):
        if side != Side.police:
            return
        action = cheater.act(env, random.Random(0))  # its choice here, as it will make it
        if env.encoding.police.kind(action) == PoliceActionKind.arrest:
            arrests.append(env.encoding.police.target(action) == jackSpot(env.game))

    cheater = makePolicy(Side.police, "cheater")
    for seed in range(3):  # the env refuses an illegal action
        env = WhitechapelEnv(Episode.game)
        game = playWholeGame(env, makePolicy(Side.jack, "evasive"), cheater, seed, checkArrests)
        assert game.winner in (Side.jack, Side.police)
    assert arrests and all(arrests)  # every arrest it makes is of Jack


@pytest.mark.slow
def test_the_cheater_beats_the_heuristic_police():
    def policeWins(police):
        jack = makePolicy(Side.jack, "evasive")
        envs = [
            play(jack, makePolicy(Side.police, police), 500 + s, env=WhitechapelEnv(Episode.game)) for s in range(20)
        ]
        return np.mean([e.infos[Side.jack][EPISODE_END].winner == Side.police for e in envs])

    assert policeWins("cheater") > policeWins("heuristic") + 0.1
