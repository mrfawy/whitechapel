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


def test_a_sides_potential_parts_name_its_shapers_and_add_up_to_its_potential():
    env = WhitechapelEnv(episode=Episode.night)
    named: dict[Side, set[str]] = {Side.jack: set(), Side.police: set()}

    def checkParts(side: Side) -> None:
        parts = env.potentialParts(side)
        assert sum(parts.values()) == pytest.approx(env.potential(side))
        named[side] |= set(parts)

    playRandomly(env, seed=5, onDecision=checkParts)
    assert named[Side.jack] == {"jackDistance"}  # each shaper is named after its weight in the reward config
    assert named[Side.police] == {"policeDistance", "policeRoute", "policeLocation", "policeHideout"}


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


def test_police_distance_shaping_telescopes(graphFacade):  # R5: with gamma=1, total shaping = -phi(first decision)
    config = RewardConfig(outcome=0, gammaPolice=1.0)
    env = WhitechapelEnv(rewardConfig=config, shapers=[PoliceJackDistance(1.0, graphFacade)])
    first = {}

    def recordFirstPolicePotential(agent):
        if agent == Side.police and "phi" not in first:
            first["phi"] = env.potentials(Side.police, env.game)

    total = playRandomly(env, seed=7, onDecision=recordFirstPolicePotential)
    assert total[Side.police] == pytest.approx(-first["phi"], abs=1e-6)
    assert total[Side.jack] == 0.0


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


def test_by_default_a_game_the_police_lose_totals_negative_for_them():
    # R5: gamma 1 for the police and every potential 0 at a night's end, so each night's shaping adds up to minus
    # the potential at the police's first decision of it; each night Jack gets home before the last costs them
    # the night's outcome. A lost game still totals negative.
    firstOfNight: dict[int, float] = {}

    def recordFirstPolicePotentials(env, side):
        night = env.game.trackingFacade.night()
        if side == Side.police and night not in firstOfNight:
            firstOfNight[night] = env.potentials(Side.police, env.game)

    config = RewardConfig()
    assert config.gamma(Side.police) == 1.0
    totals = {}
    for seed in steps(20):  # the heuristic police against an evasive Jack: both a loss and a win come up soon
        firstOfNight.clear()
        env = WhitechapelEnv(Episode.game)
        jack, police = POLICIES.make(Side.jack, "evasive"), POLICIES.make(Side.police, "heuristic")
        game = playWholeGame(env, jack, police, seed, recordFirstPolicePotentials)
        outcome = 1.0 if game.winner == Side.police else -1.0
        nightsHome = env.game.trackingFacade.night()  # the nights before the last: Jack got home on each
        expected = outcome - config.nightOutcome * nightsHome - sum(firstOfNight.values())
        assert game.rewards[Side.police] == pytest.approx(expected, abs=1e-6)
        totals[outcome] = game.rewards[Side.police]
        if len(totals) == 2:
            break
    assert totals[-1.0] < 0 < totals[1.0]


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
