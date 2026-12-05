"""The opponents a league learner trains against (training/league/mixes.py), and
when a main exploiter has exploited the main or struggles (exploitation.py)."""

import numpy as np
import pytest

pytest.importorskip("tianshou")  # needs the train group

from tests.toy.toy_side import ToySide
from tests.training.league.helpers import PENNIES_TABLE, metaGameOf, onlyShares
from training.league.exploitation import exploited, struggling
from training.league.league_config import LeagueConfig
from training.league.mixes import blend, curriculumWeights, exploiterMix, mainMix, verificationWeights


def test_a_mains_mix_has_alphastars_shares_self_play_nash_and_verification():
    nash = {1: 0.75, 2: 0.25}
    verification = {3: 0.3, 4: 0.1}
    weights = mainMix(9, nash, verification, LeagueConfig())  # 35% self-play, 50% Nash, 15% verification
    assert weights == pytest.approx({9: 0.35, 1: 0.5 * 0.75, 2: 0.5 * 0.25, 3: 0.15 * 0.75, 4: 0.15 * 0.25})
    assert sum(weights.values()) == pytest.approx(1.0)


def test_with_nobody_to_verify_against_that_share_goes_to_self_play():  # as in AlphaStar
    weights = mainMix(9, {1: 1.0}, {}, LeagueConfig())
    assert weights == pytest.approx({9: 0.5, 1: 0.5})


def test_in_the_first_generation_a_main_has_only_the_nash_mix():  # no main on the other side yet
    assert mainMix(None, {1: 0.4, 2: 0.6}, {}, LeagueConfig()) == pytest.approx({1: 0.4, 2: 0.6})


def test_a_group_without_a_share_is_left_out():
    assert mainMix(9, {1: 1.0}, {3: 1.0}, LeagueConfig(**onlyShares(selfPlay=0.3))) == pytest.approx({9: 1.0})
    assert mainMix(9, {1: 1.0}, {3: 1.0}, LeagueConfig(**onlyShares(nash=2.0))) == pytest.approx({1: 1.0})


def test_a_player_in_two_groups_gets_both_shares():
    assert mainMix(9, {9: 0.5, 1: 0.5}, {}, LeagueConfig()) == pytest.approx({9: 0.5 + 0.25, 1: 0.25})


@pytest.mark.parametrize("seed", range(6))
def test_a_mains_mix_is_a_distribution(seed):
    rng = np.random.default_rng(seed)
    ids = list(range(1, int(rng.integers(2, 8))))
    nash = dict(zip(ids, rng.dirichlet(np.ones(len(ids))), strict=False))
    verification = {i: float(rng.random()) for i in ids if rng.random() < 0.5}
    shares = rng.random(3) * (rng.random(3) < 0.7)
    shares[1] += 0.01  # the Nash group always has somebody in it
    config = LeagueConfig(selfPlayShare=shares[0], nashShare=shares[1], verificationShare=shares[2])
    weights = mainMix(ids[0] if rng.random() < 0.5 else None, nash, verification, config)
    assert all(w >= 0 for w in weights.values()) and sum(weights.values()) == pytest.approx(1.0)


def test_copies_of_a_weak_player_get_no_nash_share():
    table = metaGameOf(PENNIES_TABLE + [[0.1, 0.1], [0.1, 0.1]])  # a weak runner and its copy
    greedy, random, weak, copy = table.rows
    weights = mainMix(None, table.solve().weights[ToySide.runner], {}, LeagueConfig())
    assert weights.get(weak.id, 0.0) == pytest.approx(0.0) and weights.get(copy.id, 0.0) == pytest.approx(0.0)
    assert weights[greedy.id] == pytest.approx(0.4) and weights[random.id] == pytest.approx(0.6)


def test_a_mix_needs_a_positive_share_with_somebody_in_it():
    with pytest.raises(ValueError, match="positive share"):
        mainMix(9, {1: 1.0}, {}, LeagueConfig(**onlyShares()))
    with pytest.raises(ValueError, match="positive share"):  # only the self-play share, and no main yet
        mainMix(None, {1: 1.0}, {}, LeagueConfig(**onlyShares(selfPlay=1.0)))
    with pytest.raises(ValueError, match="positive share"):
        blend([])


def test_verification_is_the_players_the_main_does_worse_against_than_its_rating():
    # the main's rating (its win rate against the Nash mix) is 30%: the runner wins little against anyone
    assert verificationWeights(0.3, {1: 0.1, 2: 0.25, 3: 0.3, 4: 0.6}) == pytest.approx({1: 0.2, 2: 0.05})
    assert verificationWeights(0.3, {3: 0.3, 4: 0.6}) == {}  # nobody below: the share goes to self-play


def test_a_curriculum_weighs_past_mains_by_x_times_1_minus_x():  # AlphaStar's f_var
    assert curriculumWeights({1: 0.5, 2: 0.1, 3: 0.0, 4: 1.0}) == pytest.approx({1: 0.25, 2: 0.09, 3: 0.0, 4: 0.0})
    assert curriculumWeights({1: 0.0, 2: 0.0}) == {1: 1.0, 2: 1.0}  # it beats none of them: evenly


def test_a_main_exploiters_mix_is_the_target_unless_it_has_a_curriculum():
    assert exploiterMix(9, {}, 0.5) == {9: 1.0}
    assert exploiterMix(9, {1: 0.25, 2: 0.75}, 0.5) == pytest.approx({9: 0.5, 1: 0.125, 2: 0.375})


def test_the_exploiter_thresholds_are_alphastars_in_a_fair_game():
    assert exploited(0.7, 0.5, 0.4) and not exploited(0.69, 0.5, 0.4)
    assert struggling(0.19, 0.5, 0.4) and not struggling(0.2, 0.5, 0.4)


def test_the_exploiter_thresholds_follow_the_sides_nash_mix_in_a_lopsided_game():
    # the runner's mix beats the chaser main 15%: an exploit at 49%, struggling below 6%
    assert exploited(0.49, 0.15, 0.4) and not exploited(0.48, 0.15, 0.4)
    assert struggling(0.05, 0.15, 0.4) and not struggling(0.06, 0.15, 0.4)
    # the chaser mix beats the runner main 85%: an exploit at 91%, struggling below 34%
    assert exploited(0.91, 0.85, 0.4) and not exploited(0.9, 0.85, 0.4)
    assert struggling(0.33, 0.85, 0.4) and not struggling(0.34, 0.85, 0.4)


def test_an_exploiter_that_wins_nothing_struggles_even_when_its_mix_wins_nothing():
    assert struggling(0.0, 0.0, 0.4) and not struggling(0.05, 0.0, 0.4)
