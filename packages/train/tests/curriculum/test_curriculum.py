"""The warm-up (train/curriculum/, doc/rl-review.md R6.6): per side, a new
network copies the side's teacher, from its games against the other side's pool."""

from pathlib import Path

import pytest

from packages.train.tests.league.helpers import saveCheckpoint
from whitechapel.agents.checkpoint import Checkpoint
from whitechapel.agents.networks import NetworkSpec
from whitechapel.core.side import Side as AnySide
from whitechapel.toy.toy import GAME, GAME_OPTION
from whitechapel.toy.toy_game import ToyGame
from whitechapel.toy.toy_side import ToySide
from whitechapel.train.curriculum import __main__ as cli
from whitechapel.train.curriculum import warm_up
from whitechapel.train.curriculum.curriculum import Curriculum
from whitechapel.train.curriculum.progress import warmupProgress
from whitechapel.train.curriculum.stages import warmUpStage
from whitechapel.train.imitation.imitation_result import ImitationResult
from whitechapel.train.imitation.imitation_task import ImitationTask
from whitechapel.train.side_roles import SideRoles

SMALL = NetworkSpec.of(hidden=8, layers=1)
# each side copies its greedy bot, from its games against the other side's pool
ROLES = {side.value: SideRoles(teacher="greedy", pool=("greedy", "random")) for side in GAME.sides}
WARM_UP = {side: warmUpStage(GAME, side, ROLES) for side in GAME.sides}


class FakeImitator:
    """Stands in for imitate.run: saves a new network at `out` and reports `rate`."""

    def __init__(self, rate: float = 0.5, teacherRate: float = 0.5):
        self.rate, self.teacherRate = rate, teacherRate
        self.calls: list[tuple[str, AnySide, NetworkSpec, int]] = []

    def __call__(self, game, task: ImitationTask, out: Path):
        stage = task.stage
        self.calls.append((stage.name, task.side, task.network, task.seed))
        Checkpoint.new(game, task.side, task.network, {"stage": stage.name}).save(out)
        return ImitationResult(self.rate, self.teacherRate, 0.75, stage.passShare)


def warmUp(tmp_path: Path, imitator: FakeImitator, side: ToySide = ToySide.runner) -> Curriculum:
    task = ImitationTask(WARM_UP[side], side, SMALL, 4)
    return Curriculum(GAME, "warm", task, imitator=imitator, root=tmp_path / "curricula")


def test_the_warm_up_leaves_the_copy_and_its_verdict_for_the_league(tmp_path):
    imitator = FakeImitator(rate=0.3, teacherRate=0.45)
    c = warmUp(tmp_path, imitator)
    result = c.run()
    expected = tmp_path / "curricula" / "warm" / "runner.pt"
    assert result == expected == Curriculum.resultOf("warm", ToySide.runner, c.dir.parent)
    assert imitator.calls == [("imitate-greedy", ToySide.runner, SMALL, 4)]
    assert Checkpoint.load(result).meta["stage"] == "imitate-greedy"
    assert c.verdictPath().read_text() == (
        "imitate-greedy: not passed, 30% against greedy, random (greedy 45%, pass at 80% of it), "
        "its moves 75% of the time\n"
    )


def test_a_side_whose_network_is_there_is_never_trained_again(tmp_path):
    imitator = FakeImitator()
    warmUp(tmp_path, imitator).run()
    warmUp(tmp_path, imitator).run()
    assert len(imitator.calls) == 1
    # a running league's warm-up, whatever made it, keeps its base networks
    earlier = tmp_path / "curricula" / "warm" / "chaser.pt"
    Checkpoint.new(GAME, ToySide.chaser, SMALL, {"run": "an earlier warm-up"}).save(earlier)
    warmUp(tmp_path, imitator, ToySide.chaser).run()
    assert len(imitator.calls) == 1 and Checkpoint.load(earlier).meta["run"] == "an earlier warm-up"


def test_the_warm_up_progress_says_which_sides_are_done(tmp_path):
    warmUp(tmp_path, FakeImitator(rate=0.5, teacherRate=0.5)).run()
    lines = warmupProgress(GAME.sides, tmp_path / "curricula")
    assert lines[:2] == ["warm-up warm:", "  runner: done"] and lines[2].startswith("    imitate-greedy: PASSED")
    assert lines[3:] == ["  chaser: not yet"]


def test_the_command_line_makes_the_runners_network_then_the_chasers(monkeypatch):
    runs = []
    monkeypatch.setattr(warm_up, "Curriculum", lambda *a, **k: type("Run", (), {"run": lambda self: runs.append(a)})())
    roles = [f"--{side.value}-{role}" for side in ToySide for role in ("teacher", "pool")]
    given = [arg for flag in roles for arg in (flag, "greedy", *(("random",) if flag.endswith("pool") else ()))]
    network = ["--actor-net", "gnn", "--actor-layers", "2", "--actor-hidden", "32"]
    cli.main([*GAME_OPTION, "--name", "warm1", *network, *given])
    assert all(isinstance(r[0], ToyGame) for r in runs)  # the game --game names
    assert [(r[1], r[2].side, r[2].stage) for r in runs] == [("warm1", side, WARM_UP[side]) for side in ToySide]
    assert runs[0][2].network == NetworkSpec.of(hidden=32, layers=2)
    runs.clear()
    cli.main([*GAME_OPTION, "--name", "p", "--side", "chaser", *given])
    assert [r[2].side for r in runs] == [ToySide.chaser]


def test_the_command_reads_a_config_file_as_the_other_commands_do(monkeypatch, tmp_path):
    runs = []
    monkeypatch.setattr(warm_up, "Curriculum", lambda *a, **k: type("Run", (), {"run": lambda self: runs.append(a)})())
    file = tmp_path / "warm_up.toml"
    file.write_text(
        f'game = "{GAME_OPTION[1]}"\nname = "w"\nside = "chaser"\n'
        '[chaser]\nteacher = "greedy"\n[runner]\npool = ["greedy", "random"]\n[actor]\nhidden = 32\n'
    )
    cli.main(["--config", str(file)])
    [(_, name, task)] = runs
    expected = ("w", ToySide.chaser, WARM_UP[ToySide.chaser], NetworkSpec.of(hidden=32))
    assert (name, task.side, task.stage, task.network) == expected


def test_the_command_line_hands_each_side_its_teacher_and_the_other_sides_pool(monkeypatch, tmp_path):
    runner = str(saveCheckpoint(tmp_path / "fast1" / "deploy" / "runner.pt", ToySide.runner))
    chaser = str(saveCheckpoint(tmp_path / "fast1" / "deploy" / "chaser.pt", ToySide.chaser))
    runs = []
    monkeypatch.setattr(warm_up, "Curriculum", lambda *a, **k: type("Run", (), {"run": lambda self: runs.append(a)})())
    roles = ["--chaser-teacher", chaser, "--runner-pool", "greedy", runner]
    cli.main([*GAME_OPTION, "--name", "w2", "--side", "chaser", *roles])
    [(_, _, task)] = runs
    assert task.side == ToySide.chaser and (task.stage.teacher, task.stage.opponents) == (chaser, ("greedy", runner))


def test_a_side_copies_its_teacher_from_its_games_against_the_other_sides_pool():
    roles = {
        "runner": SideRoles(pool=("greedy", "training/leagues/fast1/deploy/runner.pt")),
        "chaser": SideRoles(teacher="fast1/deploy/chaser.pt"),
    }
    chaser = warmUpStage(GAME, ToySide.chaser, roles)
    assert (chaser.name, chaser.teacher) == ("imitate-import-fast1-chaser", "fast1/deploy/chaser.pt")
    assert chaser.opponents == ("greedy", "training/leagues/fast1/deploy/runner.pt")
    recording = GAME.warmUp(ToySide.chaser)  # how much the game says to record
    assert (chaser.decisions, chaser.keep) == (recording.decisions, recording.keep)
    assert chaser.maxRounds == 1  # from the teacher's own games (behavioural cloning)


def test_a_teacher_that_sees_more_is_copied_over_its_rounds_on_the_new_networks_own_games():
    roles = {"runner": SideRoles(pool=("greedy",)), "chaser": SideRoles(teacher="oracle", teacherMaxRounds=4)}
    assert warmUpStage(GAME, ToySide.chaser, roles).maxRounds == 4


def test_a_warm_up_needs_the_sides_teacher_and_the_other_sides_pool():
    with pytest.raises(ValueError, match=r"needs a chaser teacher: set teacher in the \[chaser\] table"):
        warmUpStage(GAME, ToySide.chaser, {"runner": SideRoles(pool=("greedy",))})
    with pytest.raises(ValueError, match=r"set pool in the \[runner\] table"):
        warmUpStage(GAME, ToySide.chaser, {"chaser": SideRoles(teacher="greedy")})


def test_the_verdict_names_an_imported_teacher_by_its_league(tmp_path):
    roles = {**ROLES, "chaser": SideRoles(teacher="training/leagues/fast1/deploy/chaser.pt")}
    stage = warmUpStage(GAME, ToySide.chaser, roles)
    imitator = FakeImitator(0.9, 0.95)
    task = ImitationTask(stage, ToySide.chaser, SMALL, 0)
    c = Curriculum(GAME, "w2", task, imitator=imitator, root=tmp_path / "curricula")
    c.run()
    assert c.verdictPath().read_text() == (
        "imitate-import-fast1-chaser: PASSED, 90% against greedy, random "
        "(import-fast1-chaser 95%, pass at 80% of it), its moves 75% of the time\n"
    )
