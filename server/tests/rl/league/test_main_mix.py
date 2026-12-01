"""The opponent mix a main trains against (mixes.mainMix)."""

import numpy as np
import pytest

pytest.importorskip("tianshou")  # needs the train group

from rl.side import Side
from tests.rl.league.helpers import NO_SHARES, PENNIES_TABLE, metaGameOf, transientPlayers
from training.league.league_config import LeagueConfig
from training.league.mixes import mainMix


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
