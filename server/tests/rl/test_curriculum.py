"""Curricula (doc/rl-review.md R6.6): a ladder of stages before the league."""

from rl.episode import Episode
from rl.networks import NetworkKind, NetworkSpec
from rl.policies import make
from rl.side import Side
from tests.rl.curriculum_fakes import StageTrainer
from training.curriculum import __main__ as cli
from training.curriculum.curriculum import Curriculum
from training.curriculum.stage import Stage
from training.curriculum.stages import JACK, POLICE

STAGES = [
    Stage("fixed-night", "random", Episode.night, passAt=0.8, budget=1000, fixedSeed=3),
    Stage("nights-random", "random", Episode.night, passAt=0.6, budget=2000),
    Stage("games-heuristic", "heuristic", Episode.game, passAt=0.2, budget=3000),
]


def curriculum(tmp_path, passes, stages=STAGES) -> Curriculum:
    return Curriculum(
        "test",
        Side.jack,
        stages,
        envs=2,
        network=NetworkSpec(hidden=8, layers=3),
        trainer=StageTrainer(tmp_path / "runs", passes),
        root=tmp_path / "curricula",
    )


def fake(c: Curriculum) -> StageTrainer:
    """The curriculum's trainer: the fake that recorded its calls."""
    assert isinstance(c.trainer, StageTrainer)
    return c.trainer


def test_the_stages_run_in_order_each_from_the_last_ones_network(tmp_path):
    c = curriculum(tmp_path, {"fixed-night": True, "nights-random": True, "games-heuristic": True})
    result = c.run()
    calls = fake(c).calls
    assert [call.stage for call in calls] == ["fixed-night", "nights-random", "games-heuristic"]
    first = calls[0].config
    assert first.init is None and first.network == NetworkSpec(hidden=8, layers=3)  # a new network
    assert calls[1].config.init == str(c.stagePath(STAGES[0])) and calls[2].config.init == str(c.stagePath(STAGES[1]))
    assert result == c.result() and result.read_text() == "games-heuristic best"


def test_the_first_stage_starts_a_new_network_of_the_given_spec(tmp_path):
    trainer = StageTrainer(tmp_path / "runs", {})
    Curriculum(
        "gat",
        Side.jack,
        STAGES[:1],
        network=NetworkSpec(NetworkKind.gat, hidden=16, layers=2),
        trainer=trainer,
        root=tmp_path / "curricula",
    ).run()
    assert trainer.calls[0].config.network == NetworkSpec(NetworkKind.gat, hidden=16, layers=2)


def test_a_stage_trains_as_its_rung_says(tmp_path):
    c = curriculum(tmp_path, {})
    c.run()
    first, second, third = (call.config for call in fake(c).calls)
    assert (first.opponentLabel, first.episode, first.fixedSeed, first.passAt, first.decisions) == (
        "random",
        Episode.night,
        3,
        0.8,
        1000,
    )
    assert (first.side, first.epoch, first.envs, first.evalEpisodes, first.seed) == (Side.jack, 1000, 2, 40, 1)
    assert second.fixedSeed is None and third.episode == Episode.game and third.opponentLabel == "heuristic"
    assert (second.network, second.seed) == (None, 2)  # from the last stage's network
    assert all(not config.fullBudget for config in (first, second, third))  # a stage stops once it passes
    assert fake(c).calls[2].opponent.name == make(Side.police, "heuristic").name  # the stage's opponent


def test_a_passed_stage_hands_on_its_passing_network_a_failed_one_its_last(tmp_path):
    c = curriculum(tmp_path, {"fixed-night": True})
    c.run()
    assert c.stagePath(STAGES[0]).read_text() == "fixed-night best"
    assert c.stagePath(STAGES[1]).read_text() == "nights-random last"


def test_the_summary_says_which_stages_passed(tmp_path):
    c = curriculum(tmp_path, {"fixed-night": True})
    c.run()
    summary = c.summaryPath().read_text()
    assert "fixed-night: PASSED" in summary and "nights-random: not passed" in summary
    assert f"result: {c.result()}" in summary


def test_a_rerun_skips_the_finished_stages(tmp_path):
    c = curriculum(tmp_path, {}, stages=STAGES[:2])
    c.run()
    again = curriculum(tmp_path, {}, stages=STAGES)  # one more stage since
    again.run()
    assert [call.stage for call in fake(again).calls] == ["games-heuristic"]
    assert fake(again).calls[0].config.init == str(c.stagePath(STAGES[1]))


def test_jacks_curriculum_goes_from_easy_to_hard():
    assert JACK[0].fixedSeed is not None and JACK[0].opponent == "random" and JACK[0].episode == Episode.night
    assert [s.episode for s in JACK] == sorted((s.episode for s in JACK), key=lambda e: e != Episode.night)
    assert JACK[-1].opponent == "heuristic" and JACK[-1].episode == Episode.game
    assert len({s.name for s in JACK}) == len(JACK)


def test_the_command_line_runs_a_sides_curriculum(tmp_path, monkeypatch):
    runs = []
    monkeypatch.setattr(cli, "Curriculum", lambda *a, **k: type("Run", (), {"run": lambda self: runs.append(a)})())
    cli.main(["--name", "jack1", "--envs", "3"])
    jack, police = runs  # both sides by default: Jack first
    assert jack[:2] == ("jack1", Side.jack) and jack[2] == JACK and jack[3:5] == (3, NetworkSpec())
    assert police[:2] == ("jack1", Side.police) and police[2] == POLICE
    runs.clear()
    cli.main(["--name", "p", "--side", "police"])
    assert [r[1] for r in runs] == [Side.police]


def test_the_police_curriculum_starts_against_a_jack_heading_straight_home():
    first = POLICE[0]
    assert first.fixedSeed is not None and first.opponent == "shortest_path" and first.episode == Episode.night
    assert POLICE[-1].opponent == "evasive" and POLICE[-1].episode == Episode.game


def test_each_sides_stages_have_their_own_folder(tmp_path):
    jack = curriculum(tmp_path, {})
    policeStages = [Stage("fixed-night", "shortest_path", Episode.night, passAt=0.6, budget=1000, fixedSeed=3)]
    police = Curriculum(
        "test",
        Side.police,
        policeStages,
        trainer=StageTrainer(tmp_path / "runs", {}),
        root=tmp_path / "curricula",
    )
    assert jack.stagePath(STAGES[0]) != police.stagePath(policeStages[0])  # both have a fixed-night stage
    jack.run()
    police.run()
    assert jack.result().name == "jack.pt" and police.result().name == "police.pt"
    assert jack.summaryPath() != police.summaryPath()


def test_a_resumed_run_keeps_the_finished_stages_verdicts_in_its_summary(tmp_path):
    curriculum(tmp_path, {"fixed-night": True}, stages=STAGES[:1]).run()
    again = curriculum(tmp_path, {}, stages=STAGES[:2])
    again.run()
    summary = again.summaryPath().read_text()
    assert "fixed-night: PASSED" in summary and "nights-random: not passed" in summary
