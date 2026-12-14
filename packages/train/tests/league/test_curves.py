"""The league's TensorBoard curves (league_curves.py)."""

import pytest

from packages.train.tests.league.fakes import FakeTrainer
from packages.train.tests.league.helpers import (
    GAME,
    POOLS,
    exploitersBeatTheMains,
    networkVsBots,
    newLeague,
    ratesByRole,
    tensorBoardEvents,
)
from whitechapel.core.testing.present import present
from whitechapel.toy.toy_side import ToySide
from whitechapel.train.league.meta_game import MetaGame
from whitechapel.train.league.mixes import MIN_WEIGHT
from whitechapel.train.league.models import PlayerKind, Role
from whitechapel.train.league.progress import exploitability
from whitechapel.train.league.registry import Registry


def test_tensorboard_records_the_league_curves(tmp_path):
    trainer = FakeTrainer(tmp_path / "runs", rate=ratesByRole(0.7, lambda generation: 0.6), randomRate=0.2)
    lg = newLeague(tmp_path, name="tb", score=exploitersBeatTheMains, trainer=trainer)
    lg.run(generations=2)
    events = tensorBoardEvents(tmp_path, "tb")
    assert set(events.Tags()["scalars"]) == _expectedTags()
    curves = Curves(events)
    for side in ToySide:
        _assertSideCurves(curves, lg.registry, side)
        _assertExploiterCurves(curves, lg.registry, side)
    _assertYardsticks(curves)
    _assertPsroCurves(curves, lg.registry)


class Curves:
    """The last values of a league's TensorBoard curves."""

    def __init__(self, events):
        self.events = events

    def steps(self, tag: str) -> list[int]:
        return [e.step for e in self.events.Scalars(tag)]

    def last(self, tag: str) -> float:
        return self.events.Scalars(tag)[-1].value


def _expectedTags() -> set[str]:
    expected = {"league/value", "psro/nash_conv"}
    for side in ToySide:
        expected |= {f"league/{side.value}_population", f"league/{side.value}_support"}
        expected |= {f"bots/{side.value}_{name}_rating" for name in POOLS[side]}
        expected |= {f"train/{side.value}_{role.tag}_{rate}" for role in Role for rate in ("rate", "random_rate")}
        expected |= {f"main/{side.value}_rating", f"main/{side.value}_worst_case"}
        expected |= {f"yardstick/{side.value}_vs_{name}" for name in POOLS[side.opponent]}
        expected |= {f"psro/{side.value}_main_gain", f"exploit/{side.value}_league_exploiter_vs_mix"}
        expected |= {f"psro/{side.value}_exploitability", f"strength/{side.value}_main"}
        expected |= {
            f"exploit/{side.value}_{name}"
            for name in ("main_exploiter_check", "mix_vs_main", "main_exploiter_probe")
            + ("main_exploiter_exploited", "main_exploiter_runs")
        }
    return expected


def _assertSideCurves(curves: Curves, r: Registry, side: ToySide) -> None:
    """The population, the training runs' rates and the main's rating, per generation."""
    members = r.population.players(side)
    assert curves.steps(f"league/{side.value}_population") == [1, 2]
    assert curves.last(f"league/{side.value}_population") == len(members)
    assert curves.last(f"league/{side.value}_support") == sum(1 for p in members if p.weight > MIN_WEIGHT)
    assert curves.steps(f"train/{side.value}_main_exploiter_rate") == [1, 2]
    assert curves.last(f"train/{side.value}_main_rate") == pytest.approx(0.7)
    assert curves.last(f"train/{side.value}_main_exploiter_rate") == pytest.approx(0.6)
    assert curves.last(f"train/{side.value}_league_exploiter_rate") == pytest.approx(0.6)
    assert curves.last(f"train/{side.value}_main_random_rate") == pytest.approx(0.2)
    assert curves.last(f"train/{side.value}_main_exploiter_random_rate") == pytest.approx(0.2)
    main = present(r.population.latestChampion(side))
    assert curves.last(f"main/{side.value}_rating") == pytest.approx(main.rating, abs=1e-6)
    assert curves.last(f"main/{side.value}_worst_case") == pytest.approx(0.1)  # against the other side's exploiters
    for bot in (p for p in members if p.kind == PlayerKind.bot):
        assert curves.last(f"bots/{side.value}_{bot.name}_rating") == pytest.approx(bot.rating, abs=1e-6)


def _assertExploiterCurves(curves: Curves, r: Registry, side: ToySide) -> None:
    """The main exploiter starts from the base network (even against the main)
    and beats the main 90% at the end."""
    verdict = present(r.generations.verdict(present(r.generations.response(2, side, Role.exploiter)).id))
    assert curves.last(f"exploit/{side.value}_main_exploiter_probe") == pytest.approx(0.5)
    assert curves.last(f"exploit/{side.value}_main_exploiter_check") == pytest.approx(0.9)
    assert curves.last(f"exploit/{side.value}_mix_vs_main") == pytest.approx(present(verdict.mixRate))
    assert curves.last(f"exploit/{side.value}_main_exploiter_exploited") == 1.0
    assert curves.last(f"exploit/{side.value}_main_exploiter_runs") == 1.0  # it exploited the main and reset
    assert curves.last(f"exploit/{side.value}_league_exploiter_vs_mix") == pytest.approx(0.6)


def _assertYardsticks(curves: Curves) -> None:
    """Against the fixed pool (the other side's bots): the runner 80%, 30% and
    30%; the chaser holds every runner bot to 20%."""
    assert curves.last("yardstick/runner_vs_random") == pytest.approx(0.8)
    assert curves.last("yardstick/runner_vs_greedy") == curves.last("yardstick/runner_vs_tracker") == pytest.approx(0.3)
    assert all(curves.last(f"yardstick/chaser_vs_{name}") == pytest.approx(0.8) for name in POOLS[ToySide.runner])
    assert curves.last("strength/runner_main") == pytest.approx(1.4 / 3)
    assert curves.last("strength/chaser_main") == pytest.approx(0.8)


def _assertPsroCurves(curves: Curves, r: Registry) -> None:
    """The league's value, each main's gain over the start mix, the exploitability and NashConv."""
    assert [(e.step, e.value) for e in curves.events.Scalars("league/value")] == [
        (g.id, pytest.approx(g.value, abs=1e-6)) for g in r.generations.all()
    ]
    table = MetaGame.of(r.population.players(ToySide.runner), r.population.players(ToySide.chaser), r.matches.all())
    gains = [table.gain(present(r.population.latestChampion(side)), r.generations.startMix(2)) for side in ToySide]
    assert [curves.last(f"psro/{side.value}_main_gain") for side in ToySide] == pytest.approx(gains, abs=1e-6)
    assert curves.steps("psro/nash_conv") == [1, 2]
    exploits = {g: (present(runner), present(chaser)) for g, runner, chaser in exploitability(GAME, r)}
    assert [curves.last(f"psro/{side.value}_exploitability") for side in ToySide] == pytest.approx(list(exploits[2]))
    assert curves.last("psro/nash_conv") == pytest.approx(sum(exploits[2]), abs=1e-6)


def test_tensorboard_without_exploiters_records_no_exploiter_curves(tmp_path):
    lg = newLeague(tmp_path, name="tb-mains", score=networkVsBots, mainExploiters=False, leagueExploiters=False)
    lg.run(generations=1)
    tags = set(tensorBoardEvents(tmp_path, "tb-mains").Tags()["scalars"])
    assert not any("exploit" in tag for tag in tags)
    for side in ToySide:
        assert {
            f"train/{side.value}_main_rate",
            f"train/{side.value}_main_random_rate",
            f"main/{side.value}_rating",
            f"main/{side.value}_worst_case",
        } <= tags
