"""The league's TensorBoard curves (league_curves.py)."""

import pytest

from packages.train.tests.league.fakes import FakeTrainer
from packages.train.tests.league.helpers import (
    POOLS,
    WHOLE_GAMES,
    exploitersBeatTheMains,
    networkVsBots,
    newLeague,
    ratesByRole,
    tensorBoardEvents,
)
from thoth.core.testing.present import present
from thoth.train.league.league_ratings import LeagueRatings
from thoth.train.league.models import PlayerKind, Role
from thoth.train.league.registry import Registry
from toychase.toy_side import ToySide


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


class Curves:
    """The last values of a league's TensorBoard curves."""

    def __init__(self, events):
        self.events = events

    def steps(self, tag: str) -> list[int]:
        return [e.step for e in self.events.Scalars(tag)]

    def last(self, tag: str) -> float:
        return self.events.Scalars(tag)[-1].value


def _expectedTags() -> set[str]:
    expected = set()
    for side in ToySide:
        expected |= {f"league/{side.value}_population"}
        expected |= {f"bots/{side.value}_{name}_rating" for name in POOLS[side]}
        expected |= {f"train/{side.value}_{role.tag}_{rate}" for role in Role for rate in ("rate", "random_rate")}
        expected |= {f"main/{side.value}_rating", f"main/{side.value}_worst_case"}
        expected |= {f"yardstick/{side.value}_vs_{name}" for name in POOLS[side.opponent]}
        expected |= {f"strength/{side.value}_main"}
        expected |= {
            f"exploit/{side.value}_{name}"
            for name in ("main_exploiter_check", "side_vs_main", "main_exploiter_probe")
            + ("main_exploiter_exploited", "main_exploiter_runs")
        }
    return expected


def _assertSideCurves(curves: Curves, r: Registry, side: ToySide) -> None:
    """The population, the training runs' rates and the main's rating, per generation."""
    members = r.population.players(side)
    assert curves.steps(f"league/{side.value}_population") == [1, 2]
    assert curves.last(f"league/{side.value}_population") == len(members)
    assert curves.steps(f"train/{side.value}_main_exploiter_rate") == [1, 2]
    assert curves.last(f"train/{side.value}_main_rate") == pytest.approx(0.7)
    assert curves.last(f"train/{side.value}_main_exploiter_rate") == pytest.approx(0.6)
    assert curves.last(f"train/{side.value}_league_exploiter_rate") == pytest.approx(0.6)
    assert curves.last(f"train/{side.value}_main_random_rate") == pytest.approx(0.2)
    assert curves.last(f"train/{side.value}_main_exploiter_random_rate") == pytest.approx(0.2)
    main = present(r.population.latestChampion(side))
    ratings = LeagueRatings.of(r, ToySide.runner)
    assert curves.last(f"main/{side.value}_rating") == pytest.approx(present(ratings.rating(main)).value, abs=1e-3)
    assert curves.last(f"main/{side.value}_worst_case") == pytest.approx(0.1)  # against the other side's exploiters
    for bot in (p for p in members if p.kind == PlayerKind.bot):
        assert curves.last(f"bots/{side.value}_{bot.name}_rating") == pytest.approx(
            present(ratings.rating(bot)).value, abs=1e-3
        )


def _assertExploiterCurves(curves: Curves, r: Registry, side: ToySide) -> None:
    """The main exploiter starts from the base network (even against the main)
    and beats the main 90% at the end."""
    verdict = present(r.generations.verdict(present(r.generations.response(2, side, Role.exploiter)).id))
    assert curves.last(f"exploit/{side.value}_main_exploiter_probe") == pytest.approx(0.5)
    assert curves.last(f"exploit/{side.value}_main_exploiter_check") == pytest.approx(0.9)
    assert curves.last(f"exploit/{side.value}_side_vs_main") == pytest.approx(present(verdict.sideRate))
    assert curves.last(f"exploit/{side.value}_main_exploiter_exploited") == 1.0
    assert curves.last(f"exploit/{side.value}_main_exploiter_runs") == 1.0  # it exploited the main and reset


def _assertYardsticks(curves: Curves) -> None:
    """Against the fixed pool (the other side's bots): the runner 80%, 30% and
    30%; the chaser holds every runner bot to 20%."""
    assert curves.last("yardstick/runner_vs_random") == pytest.approx(0.8, abs=WHOLE_GAMES)
    assert curves.last("yardstick/runner_vs_greedy") == pytest.approx(0.3, abs=WHOLE_GAMES)
    assert curves.last("yardstick/runner_vs_tracker") == pytest.approx(0.3, abs=WHOLE_GAMES)
    assert all(
        curves.last(f"yardstick/chaser_vs_{name}") == pytest.approx(0.8, abs=WHOLE_GAMES)
        for name in POOLS[ToySide.runner]
    )
    assert curves.last("strength/runner_main") == pytest.approx(1.4 / 3, abs=WHOLE_GAMES)
    assert curves.last("strength/chaser_main") == pytest.approx(0.8, abs=WHOLE_GAMES)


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
