"""Reward shaping (doc/rl-review.md R5): the terms, the shapers made of them, and the env using them."""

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
from whitechapel.env.rl.shaping import SHAPERS, JackHome, PolicePursuit, PoliceRoute, terms
from whitechapel.env.rl.side import Side
from whitechapel.env.rl.whole_game import playWholeGame


@pytest.fixture(scope="module")
def graphFacade():
    return GraphFacade()


def playRandomly(env, seed: int) -> dict:
    """A whole game with random legal actions; the total reward per side."""
    return playWholeGame(env, *randomPolicies(), seed).rewards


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


# ---------- the terms ----------


def test_jacks_distance_home_is_the_normalised_path_to_his_hideout(graphFacade):
    env = WhitechapelEnv()
    env.reset(seed=4)
    trackingFacade = env.game.trackingFacade
    expected = (
        loadBoard().spotDistances[present(trackingFacade.jackLocation()).idx, present(trackingFacade.hideout()).idx]
        / loadBoard().longestPath
    )
    assert terms.jackDistanceHome(env.game) == pytest.approx(expected)


def test_the_officers_distance_to_jack_is_the_nearest_officers_normalised_path(graphFacade):
    env = WhitechapelEnv()
    for seed in range(5):
        env.reset(seed=seed)
        trackingFacade = env.game.trackingFacade
        jack = trackingFacade.jackLocation()
        nearest = min(
            nearestSpotDistance(graphFacade, jack, trackingFacade.policeLocation(Actor(actorType=a))) for a in OFFICERS
        )
        assert terms.officerDistanceToJack(env.game) == pytest.approx(nearest / loadBoard().longestPath)
        assert 0.0 <= terms.officerDistanceToJack(env.game) <= 1.0


def test_the_belief_terms_are_logs_of_the_belief_at_the_truth():
    env = WhitechapelEnv()
    env.reset(seed=6)
    trackingFacade = env.game.trackingFacade
    belief = trackingFacade.belief
    assert terms.beliefAtJack(env.game) == pytest.approx(
        np.log(belief.locationBelief()[present(trackingFacade.jackLocation()).idx] + terms.BELIEF_EPS)
    )
    assert terms.beliefAtHideout(env.game) == pytest.approx(
        np.log(belief.hideoutBelief()[present(trackingFacade.hideout()).idx] + terms.BELIEF_EPS)
    )


def test_without_the_belief_the_belief_terms_are_zero():
    env = WhitechapelEnv(belief=None)
    env.reset(seed=6)
    assert terms.beliefAtJack(env.game) == terms.beliefAtHideout(env.game) == 0.0


def test_an_officer_is_never_farther_from_jacks_way_home_than_from_jack(graphFacade):
    # Jack's spot is on his way home, so the route's distance is never above the distance to him
    env = WhitechapelEnv()
    env.reset(seed=4)
    rng = random.Random(4)
    compared = 0
    for _ in steps(400):
        if all(env.terminations.values()):
            break
        if env.agent_selection == Side.police:
            assert 0.0 <= terms.officerDistanceToRoute(env.game) <= terms.officerDistanceToJack(env.game) <= 1.0
            compared += 1
        env.step(rng.choice(env.legalActions()))
    assert compared > 20


# ---------- the shapers ----------


@pytest.mark.parametrize(("side", "name"), [(side, name) for side in Side for name in SHAPERS.names(side)])
def test_every_shapers_potential_is_its_scale_factor_times_its_formula(side, name):
    shaper = SHAPERS.make(side, name)
    env = WhitechapelEnv()
    env.reset(seed=2)
    assert shaper.potential(env.game) == shaper.scaleFactor() * shaper.formula(env.game)


def test_each_side_has_its_shapers_by_name():
    assert SHAPERS.names(Side.jack) == ["home", "none"]
    assert SHAPERS.names(Side.police) == ["block", "intercept", "none", "pursuit", "route"]
    assert isinstance(SHAPERS.make(Side.police, "route"), PoliceRoute)


def test_a_name_the_side_has_no_shaper_for_is_refused_naming_the_sides_shapers():
    with pytest.raises(ValueError, match="no police shaper 'home'; the registered ones are block, intercept, none"):
        SHAPERS.make(Side.police, "home")
    with pytest.raises(ValueError, match="no jack shaper 'route'; the registered ones are home, none"):
        RewardConfig(jackShaper="route")


def test_by_default_jack_heads_home_and_the_police_pursue():
    config = RewardConfig()
    assert (config.shaper(Side.jack), config.shaper(Side.police)) == ("home", "pursuit")
    shapers = Potentials(config).shapers
    assert isinstance(shapers[Side.jack], JackHome) and isinstance(shapers[Side.police], PolicePursuit)


def test_jack_home_is_minus_his_distance_home():
    env = WhitechapelEnv()
    env.reset(seed=4)
    assert JackHome().potential(env.game) == -terms.jackDistanceHome(env.game)


def test_the_pursuit_weighs_its_four_terms():
    env = WhitechapelEnv()
    env.reset(seed=3)
    game = env.game
    expected = (
        -0.25 * terms.officerDistanceToJack(game)
        - 0.25 * terms.officerDistanceToRoute(game)
        + 0.1 * terms.beliefAtJack(game)
        + 0.05 * terms.beliefAtHideout(game)
    )
    assert PolicePursuit().potential(game) == pytest.approx(expected)


def test_without_the_belief_the_pursuit_is_its_distances_alone():
    env = WhitechapelEnv(belief=None)
    env.reset(seed=3)
    distances = -0.25 * terms.officerDistanceToJack(env.game) - 0.25 * terms.officerDistanceToRoute(env.game)
    assert PolicePursuit().potential(env.game) == pytest.approx(distances)


def test_the_route_shaper_is_a_quarter_of_minus_the_distance_to_jacks_way_home():
    env = WhitechapelEnv()
    env.reset(seed=5)
    assert PoliceRoute().potential(env.game) == pytest.approx(-0.25 * terms.officerDistanceToRoute(env.game))


def test_a_sides_potential_is_its_own_shapers():
    env = WhitechapelEnv(rewardConfig=RewardConfig(policeShaper="route"))
    env.reset(seed=3)
    assert env.potentials(Side.jack, env.game) == JackHome().potential(env.game)
    assert env.potentials(Side.police, env.game) == PoliceRoute().potential(env.game)


def test_no_shaping_pays_nothing():
    paid = []

    def recordShaping(env, side):
        paid.append(env.infos[side].get("shaping", 0.0))

    env = WhitechapelEnv(rewardConfig=RewardConfig(jackShaper="none", policeShaper="none"))
    playWholeGame(env, *randomPolicies(), 3, recordShaping)
    assert len(paid) > 50 and not any(paid)


def test_the_route_shaping_adds_up_to_zero_over_a_game(graphFacade):  # R5
    env = WhitechapelEnv(rewardConfig=RewardConfig(nightOutcome=0, policeShaper="route"))
    total = playRandomly(env, seed=7)
    assert abs(total[Side.police]) == pytest.approx(1.0, abs=1e-9)  # the outcome alone
    assert total[Side.jack] == pytest.approx(-total[Side.police], abs=1e-9)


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
