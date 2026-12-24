"""The police's formation shaper (env/rl/shaping/police_formation.py), its terms
(terms.py: `blocked`, `arrestCoverage`) and Jack's ways home they read
(jack_routes.py)."""

import random

import numpy as np
import pytest

from whitechapel.core.policy_registry import POLICIES
from whitechapel.env.components.graph.board_loader import loadBoard
from whitechapel.env.components.track.jack_tokens import JackTokens
from whitechapel.env.rl.env import WhitechapelEnv
from whitechapel.env.rl.episode import Episode
from whitechapel.env.rl.potentials import Potentials
from whitechapel.env.rl.reward_config import RewardConfig
from whitechapel.env.rl.shaping import PoliceFormation, terms
from whitechapel.env.rl.shaping.jack_routes import NO_WAY, JackRoutes
from whitechapel.env.rl.shaping.police_formation import ARREST_WEIGHT, BLOCK_WEIGHT
from whitechapel.env.rl.side import Side
from whitechapel.env.rl.whole_game import playWholeGame

BOARD = loadBoard()
ROUTES = JackRoutes(BOARD)
NONE_LEFT = JackTokens(coach=0, alley=0, movesLeft=15)


def test_the_formation_shaper_is_off_by_default_and_on_by_its_name():
    assert not isinstance(Potentials(RewardConfig()).shapers[Side.police], PoliceFormation)
    assert isinstance(Potentials(RewardConfig(policeShaper="formation")).shapers[Side.police], PoliceFormation)


def test_the_formation_shaper_is_blocking_and_arresting_weighted_at_its_size():
    env = WhitechapelEnv()
    env.reset(seed=1)
    shaper = PoliceFormation()
    formula = BLOCK_WEIGHT * terms.blocked(env.game) + ARREST_WEIGHT * terms.arrestCoverage(env.game)
    assert shaper.potential(env.game) == pytest.approx(shaper.scaleFactor() * formula)


def test_with_no_officers_and_no_tokens_jacks_way_home_is_the_spots_distance():
    rng = random.Random(0)
    spots = len(BOARD.spotDistances)
    for _ in range(40):
        start, home = rng.randrange(spots), rng.randrange(spots)
        if start == home:
            continue
        assert ROUTES.fewestMovesHome(start, home, frozenset(), NONE_LEFT) == BOARD.spotDistances[start, home]


def test_tokens_never_make_his_way_home_longer():
    rng = random.Random(1)
    spots = len(BOARD.spotDistances)
    tokens = JackTokens(coach=2, alley=2, movesLeft=15)
    for _ in range(40):
        start, home = rng.randrange(spots), rng.randrange(spots)
        if start != home:
            plain = ROUTES.fewestMovesHome(start, home, frozenset(), NONE_LEFT)
            assert ROUTES.fewestMovesHome(start, home, frozenset(), tokens) <= plain


def test_he_has_no_way_home_when_every_spot_he_can_reach_is_avoided():
    start, home = 0, int(np.argmax(BOARD.spotDistances[0]))
    everywhere = frozenset(range(len(BOARD.spotDistances))) - {start}
    assert ROUTES.fewestMovesHome(start, home, frozenset(), NONE_LEFT, avoid=everywhere) == NO_WAY


def test_jacks_earliest_arrival_is_zero_where_he_stands_and_the_spots_distance_elsewhere():
    arrival = ROUTES.earliestArrival(5, frozenset(), NONE_LEFT)
    assert arrival[5] == 0
    assert np.array_equal(arrival, BOARD.spotDistances[5].astype(float))


def test_the_formation_terms_stay_between_zero_and_one_through_a_game():
    formation = (terms.blocked, terms.arrestCoverage)
    seen = []

    def record(env, side):
        facade = env.game.trackingFacade
        if side == Side.police and facade.jackLocation() is not None and facade.hideout() is not None:
            seen.append([term(env.game) for term in formation])

    for seed in range(2):
        playWholeGame(WhitechapelEnv(Episode.game), POLICIES.make(Side.jack, "evasive"),
                      POLICIES.make(Side.police, "heuristic"), seed, record)  # fmt: skip
    values = np.array(seen)
    assert len(values) > 50 and values.min() >= 0.0 and values.max() <= 1.0


def test_jacks_next_spots_are_his_normal_moves_and_with_tokens_his_alleys_and_coach_rides():
    plain = ROUTES.nextSpots(5, frozenset(), NONE_LEFT)
    assert plain == set(BOARD.normalMoves(5, frozenset()))
    withTokens = ROUTES.nextSpots(5, frozenset(), JackTokens(coach=1, alley=1, movesLeft=15))
    assert plain < withTokens and set(BOARD.alleyDestinations[5]) <= withTokens
    lastMove = ROUTES.nextSpots(5, frozenset(), JackTokens(coach=1, alley=0, movesLeft=1))
    assert lastMove == plain  # a coach needs two moves left
