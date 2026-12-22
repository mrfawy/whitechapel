"""Reward shaping (doc/rl-review.md R5): the shapers, their sum, and the env using them."""

import random

import numpy as np
import pytest

from whitechapel.core.policy_registry import POLICIES
from whitechapel.core.testing.bounded import steps
from whitechapel.core.testing.present import present
from whitechapel.env.components.graph.board_loader import loadBoard
from whitechapel.env.components.graph.graph_facade import GraphFacade
from whitechapel.env.components.track.actor import Actor
from whitechapel.env.components.track.actor_type import OFFICERS
from whitechapel.env.rl.env import WhitechapelEnv
from whitechapel.env.rl.episode import Episode
from whitechapel.env.rl.observations.police_observation import PRIVILEGED_FIELDS
from whitechapel.env.rl.potentials import Potentials
from whitechapel.env.rl.reward_config import RewardConfig
from whitechapel.env.rl.shaping import (
    JackHideoutDistance,
    PoliceHideoutBelief,
    PoliceJackDistance,
    PoliceLocationBelief,
    PoliceRouteDistance,
)
from whitechapel.env.rl.side import Side
from whitechapel.env.rl.whole_game import playWholeGame


@pytest.fixture(scope="module")
def graphFacade():
    return GraphFacade()


def playRandomly(env, seed: int, onDecision=None) -> dict:
    """A whole game with random legal actions; the total reward per side."""
    random = (POLICIES.make(Side.jack, "random"), POLICIES.make(Side.police, "random"))
    game = playWholeGame(env, *random, seed, onTurn=lambda env, side: onDecision and onDecision(side))
    return game.rewards


# ---------- the crossing-to-spot distances ----------


def nearestSpotDistance(graphFacade, spot, crossing) -> int:
    """How far a spot is from the nearest spot next to a crossing."""
    return min(graphFacade.spotDistance(spot, s) for s in graphFacade.spotsAround(crossing))


def test_crossing_distances_agree_with_the_graph(graphFacade):
    d = loadBoard().crossingDistances
    rng = random.Random(0)
    crossings = [c for c in graphFacade.crossings() if graphFacade.spotsAround(c)]
    for c in rng.sample(crossings, 40):
        for s in rng.sample(graphFacade.spots(), 40):
            assert d[c.idx, s.idx] == nearestSpotDistance(graphFacade, s, c)


def test_a_crossing_is_next_to_the_spots_around_it(graphFacade):
    d = loadBoard().crossingDistances
    for c in graphFacade.crossings()[:50]:
        for s in graphFacade.spotsAround(c):
            assert d[c.idx, s.idx] == 0


def test_mid_street_crossings_get_finite_distances(graphFacade):
    d = loadBoard().crossingDistances
    midStreet = [c for c in graphFacade.crossings() if not graphFacade.spotsAround(c)]
    assert midStreet  # the board has two
    for c in midStreet:
        assert d[c.idx].max() <= loadBoard().longestPath


# ---------- each shaper ----------


def test_jack_hideout_distance_is_minus_the_normalised_path_to_his_hideout(graphFacade):
    env = WhitechapelEnv()
    env.reset(seed=4)
    trackingFacade = env.game.trackingFacade
    expected = (
        -loadBoard().spotDistances[present(trackingFacade.jackLocation()).idx, present(trackingFacade.hideout()).idx]
        / loadBoard().longestPath
    )
    assert JackHideoutDistance(1.0, graphFacade).potential(env.game) == pytest.approx(expected)


def test_police_jack_distance_is_minus_the_nearest_officers_normalised_path(graphFacade):
    env = WhitechapelEnv()
    shaper = PoliceJackDistance(1.0, graphFacade)
    for seed in range(5):
        env.reset(seed=seed)
        trackingFacade = env.game.trackingFacade
        jack = trackingFacade.jackLocation()
        nearest = min(
            nearestSpotDistance(graphFacade, jack, trackingFacade.policeLocation(Actor(actorType=a))) for a in OFFICERS
        )
        assert shaper.potential(env.game) == pytest.approx(-nearest / loadBoard().longestPath)
        assert -1.0 <= shaper.potential(env.game) <= 0.0


def test_a_shaper_scales_its_potential_by_its_weight(graphFacade):
    env = WhitechapelEnv()
    env.reset(seed=2)
    shaper = PoliceJackDistance(2.5, graphFacade)
    assert shaper(env.game) == pytest.approx(2.5 * shaper.potential(env.game))


def test_only_the_belief_shapers_read_the_belief(graphFacade):
    assert PoliceLocationBelief(0.1, 1e-3).readsBelief and PoliceHideoutBelief(0.1, 1e-3).readsBelief
    assert (
        not JackHideoutDistance(1.0, graphFacade).readsBelief and not PoliceJackDistance(1.0, graphFacade).readsBelief
    )


def test_the_belief_shapers_are_logs_of_the_belief_at_the_truth():
    env = WhitechapelEnv()
    env.reset(seed=6)
    trackingFacade = env.game.trackingFacade
    bt = trackingFacade.belief
    assert PoliceLocationBelief(1.0, 1e-3).potential(env.game) == pytest.approx(
        np.log(bt.locationBelief()[present(trackingFacade.jackLocation()).idx] + 1e-3)
    )
    assert PoliceHideoutBelief(1.0, 1e-3).potential(env.game) == pytest.approx(
        np.log(bt.hideoutBelief()[present(trackingFacade.hideout()).idx] + 1e-3)
    )


# ---------- the sum of shapers ----------


def test_the_default_shapers_follow_the_reward_config(graphFacade):
    config = RewardConfig(jackDistance=1.0, policeDistance=0.7, policeRoute=0.3, policeLocation=0.0, policeHideout=0.05)
    shapers = Potentials.fromConfig(config, graphFacade).shapers
    assert [(type(s), s.weight) for s in shapers] == [
        (JackHideoutDistance, 1.0),
        (PoliceJackDistance, 0.7),
        (PoliceRouteDistance, 0.3),
        (PoliceHideoutBelief, 0.05),
    ]  # weight 0: left out


def test_a_sides_potential_sums_only_its_own_shapers(graphFacade):
    env = WhitechapelEnv()
    env.reset(seed=3)
    jack, police = JackHideoutDistance(1.0, graphFacade), PoliceJackDistance(0.5, graphFacade)
    belief = PoliceLocationBelief(0.1, 1e-3)
    potentials = Potentials([jack, police, belief])
    assert potentials(Side.jack, env.game) == pytest.approx(jack(env.game))
    assert potentials(Side.police, env.game) == pytest.approx(police(env.game) + belief(env.game))
    assert potentials.readsBelief and not Potentials([jack, police]).readsBelief


def test_the_env_uses_the_shapers_it_is_given(graphFacade):
    env = WhitechapelEnv(shapers=[PoliceJackDistance(2.0, graphFacade)])
    env.reset(seed=1)
    assert env.potentials(Side.jack, env.game) == 0.0
    assert env.potentials(Side.police, env.game) == pytest.approx(
        2.0 * PoliceJackDistance(1.0, graphFacade).potential(env.game)
    )


def test_without_the_belief_a_belief_shaper_is_refused(graphFacade):
    with pytest.raises(ValueError, match="reads the police belief"):
        WhitechapelEnv(belief=None, shapers=[PoliceLocationBelief(0.1, 1e-3)])
    WhitechapelEnv(belief=None, shapers=[PoliceJackDistance(1.0, graphFacade)])  # needs no belief


def test_the_police_distance_shaping_adds_up_to_zero_over_a_game(graphFacade):  # R5
    env = WhitechapelEnv(rewardConfig=RewardConfig(nightOutcome=0), shapers=[PoliceJackDistance(1.0, graphFacade)])
    total = playRandomly(env, seed=7)
    assert abs(total[Side.police]) == pytest.approx(1.0, abs=1e-9)  # the outcome alone
    assert total[Side.jack] == pytest.approx(-total[Side.police], abs=1e-9)


def test_an_officer_is_never_farther_from_jacks_way_home_than_from_jack(graphFacade):
    # Jack's spot is on his way home, so the route's potential is never below the distance's
    route, distance = PoliceRouteDistance(1.0, graphFacade), PoliceJackDistance(1.0, graphFacade)
    env = WhitechapelEnv()
    env.reset(seed=4)
    rng = random.Random(4)
    compared = 0
    for _ in steps(400):
        if all(env.terminations.values()):
            break
        if env.agent_selection == Side.police:
            assert -1.0 <= distance.potential(env.game) <= route.potential(env.game) <= 0.0
            compared += 1
        env.step(rng.choice(env.legalActions()))
    assert compared > 20


def test_a_game_totals_its_outcome_and_nights_for_each_side_and_the_loser_always_negative():
    # R5: shaping only moves reward earlier, over every night it adds up to zero, so a game totals its outcome and
    # the nights Jack got home before the last (+ to Jack, - to the police), and the loser's total is negative
    config = RewardConfig()
    winners = set()
    for seed in steps(20):  # the heuristic police against an evasive Jack: both win soon
        env = WhitechapelEnv(Episode.game)
        jack, police = POLICIES.make(Side.jack, "evasive"), POLICIES.make(Side.police, "heuristic")
        game = playWholeGame(env, jack, police, seed)
        jackOutcome = config.outcome if game.winner == Side.jack else -config.outcome
        nights = config.nightOutcome * env.game.trackingFacade.night()  # each night before the last: Jack got home
        assert game.rewards[Side.jack] == pytest.approx(jackOutcome + nights, abs=1e-9)
        assert game.rewards[Side.police] == pytest.approx(-jackOutcome - nights, abs=1e-9)
        assert game.rewards[game.winner.opponent] < 0 < game.rewards[game.winner]
        winners.add(game.winner)
        if len(winners) == 2:
            break
    assert winners == {Side.jack, Side.police}


def test_the_shaping_still_pays_each_side_on_the_way():
    paid = {Side.jack: 0, Side.police: 0}

    def countShaping(env, side):
        paid[side] += env.infos[side].get("shaping", 0.0) != 0.0

    playWholeGame(WhitechapelEnv(Episode.game), *randomPolicies(), 3, countShaping)
    assert paid[Side.jack] > 5 and paid[Side.police] > 50


def randomPolicies():
    return POLICIES.make(Side.jack, "random"), POLICIES.make(Side.police, "random")


def test_night_outcomes_worth_as_much_as_the_game_are_refused():
    # every night but the last can be won by the game's loser: 3 x 0.34 > 1 would make a lost game total positive
    with pytest.raises(ValueError, match="a lost game would total zero or more"):
        RewardConfig(nightOutcome=0.34)
    with pytest.raises(ValueError, match="must be positive"):
        RewardConfig(outcome=0.0)


# ---------- the critic's distance fields ----------


def test_the_critic_gets_the_distances_to_jack_and_his_hideout(graphFacade):
    env = WhitechapelEnv()
    env.reset(seed=8)
    trackingFacade = env.game.trackingFacade
    hidden = env.observe(Side.police)["observation"]["privileged"]
    assert sorted(hidden) == sorted(PRIVILEGED_FIELDS)
    d = loadBoard().spotDistances
    longest = loadBoard().longestPath
    assert hidden["jack_distance"][present(trackingFacade.jackLocation()).idx] == 0.0
    assert hidden["hideout_distance"][present(trackingFacade.hideout()).idx] == 0.0
    assert np.allclose(
        hidden["jack_distance"], np.minimum(d[:, present(trackingFacade.jackLocation()).idx] / longest, 1.0)
    )
