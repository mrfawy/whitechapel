"""The warm-up (train/curriculum/, doc/rl-review.md R6.6): per side, an imitate
run whose new network copies the side's teacher, from its games against the
other side's pool."""

from pathlib import Path

import pytest

from packages.train.tests.league.helpers import saveCheckpoint
from whitechapel.agents.checkpoint import Checkpoint
from whitechapel.agents.networks import NetworkSpec
from whitechapel.toy.toy import GAME, GAME_OPTION
from whitechapel.toy.toy_game import ToyGame
from whitechapel.toy.toy_side import ToySide
from whitechapel.train.curriculum import __main__ as cli
from whitechapel.train.curriculum import warm_up
from whitechapel.train.curriculum.curriculum import Curriculum
from whitechapel.train.curriculum.progress import warmupProgress
from whitechapel.train.curriculum.stages import warmUpRun
from whitechapel.train.curriculum.warm_up_side import WarmUpSide
from whitechapel.train.imitate_config import ImitateConfig
from whitechapel.train.objective import Objective
from whitechapel.train.train_config import TrainConfig
from whitechapel.train.train_request import TrainRequest
from whitechapel.train.train_result import TrainResult
from whitechapel.train.weighted_opponent import WeightedOpponent

SMALL = NetworkSpec.of(hidden=8, layers=1)
POOL = ("greedy", "random")  # each side copies its greedy bot, from its games against the other side's pool
GREEDY = WarmUpSide(SMALL, ImitateConfig(teacher="greedy"))


class FakeTrainer:
    """Stands in for train.run on an imitate run: saves a new network as the
    run's last checkpoint and reports `rate` next to its teacher's."""

    def __init__(self, rate: float = 0.5, teacherRate: float = 0.5):
        self.rate, self.teacherRate = rate, teacherRate
        self.calls: list[TrainRequest] = []

    def __call__(self, request: TrainRequest) -> TrainResult:
        self.calls.append(request)
        config = request.config
        last = (request.checkpoints or Path()) / config.runLabel / "last.pt"
        last.parent.mkdir(parents=True)
        Checkpoint.new(request.game, config.side, config.network or SMALL, {"run": config.runLabel}).save(last)
        return TrainResult(
            config.runLabel, last, last, self.rate, 0.1, self.rate, teacherRate=self.teacherRate, agreement=0.75
        )


def warmUp(tmp_path: Path, trainer: FakeTrainer, side: ToySide = ToySide.runner) -> Curriculum:
    return Curriculum(GAME, "warm", warmUpRun(GAME, side, GREEDY, POOL, 4), trainer, root=tmp_path / "curricula")


def test_the_warm_up_leaves_the_copy_and_its_verdict_for_the_league(tmp_path):
    trainer = FakeTrainer(rate=0.3, teacherRate=0.45)
    c = warmUp(tmp_path, trainer)
    result = c.run()
    expected = tmp_path / "curricula" / "warm" / "runner.pt"
    assert result == expected == Curriculum.resultOf("warm", ToySide.runner, c.dir.parent)
    [request] = trainer.calls
    assert request.config.objective == Objective.imitate and request.config.runLabel == "warm-up-warm"
    assert request.checkpoints == tmp_path / "curricula" / "warm" / "runs"  # the run itself in the warm-up's folder
    assert Checkpoint.load(result).meta["run"] == "warm-up-warm"  # the run's last network
    assert c.verdictPath().read_text() == (
        "imitate-greedy: not passed, 30% against greedy, random (greedy 45%, pass at 80% of it), "
        "its moves 75% of the time\n"
    )


def test_a_side_whose_network_is_there_is_never_trained_again(tmp_path):
    trainer = FakeTrainer()
    warmUp(tmp_path, trainer).run()
    warmUp(tmp_path, trainer).run()
    assert len(trainer.calls) == 1
    # a running league's warm-up, whatever made it, keeps its base networks
    earlier = tmp_path / "curricula" / "warm" / "chaser.pt"
    Checkpoint.new(GAME, ToySide.chaser, SMALL, {"run": "an earlier warm-up"}).save(earlier)
    warmUp(tmp_path, trainer, ToySide.chaser).run()
    assert len(trainer.calls) == 1 and Checkpoint.load(earlier).meta["run"] == "an earlier warm-up"


def test_a_warm_up_stopped_midway_leaves_no_network_that_looks_finished(tmp_path):
    def crashing(request: TrainRequest) -> TrainResult:
        raise RuntimeError("the machine went down")

    c = Curriculum(GAME, "warm", warmUpRun(GAME, ToySide.runner, GREEDY, POOL, 4), crashing, root=tmp_path)
    with pytest.raises(RuntimeError):
        c.run()
    assert not c.result().exists()  # a resumed warm-up makes it again


def test_the_warm_up_progress_says_which_sides_are_done(tmp_path):
    warmUp(tmp_path, FakeTrainer(rate=0.5, teacherRate=0.5)).run()
    lines = warmupProgress(GAME.sides, tmp_path / "curricula")
    assert lines[:2] == ["warm-up warm:", "  runner: done"] and lines[2].startswith("    imitate-greedy: PASSED")
    assert lines[3:] == ["  chaser: not yet"]


def test_a_sides_warm_up_is_an_imitate_run_against_the_other_sides_pool():
    pool = ("greedy", "training/leagues/fast1/deploy/runner.pt")
    warm = WarmUpSide(SMALL, ImitateConfig(teacher="fast1/deploy/chaser.pt", maxRounds=4))
    run = warmUpRun(GAME, ToySide.chaser, warm, pool, 7)
    assert run == TrainConfig(
        side=ToySide.chaser,
        objective=Objective.imitate,
        trainingOpponents=tuple(WeightedOpponent(spec) for spec in pool),
        episode="full",  # the whole game
        evalGames=200,  # 100 against each of the pool
        seed=7,
        network=SMALL,
        imitate=warm.imitate,
    )
    assert run.evaluated == run.trainingOpponents  # measured against the pool it copied against


def test_a_warm_up_needs_the_sides_teacher_and_the_other_sides_pool():
    with pytest.raises(ValueError, match=r"needs a chaser teacher: set teacher in the \[chaser.imitate\] table"):
        warmUpRun(GAME, ToySide.chaser, WarmUpSide(SMALL), POOL, 0)
    with pytest.raises(ValueError, match=r"set pool in the \[runner\] table"):
        warmUpRun(GAME, ToySide.chaser, GREEDY, (), 0)


def test_the_verdict_names_an_imported_teacher_by_its_league(tmp_path):
    warm = WarmUpSide(SMALL, ImitateConfig(teacher="training/leagues/fast1/deploy/chaser.pt"))
    c = Curriculum(GAME, "w2", warmUpRun(GAME, ToySide.chaser, warm, POOL, 0), FakeTrainer(0.9, 0.95), tmp_path)
    c.run()
    assert c.verdictPath().read_text() == (
        "imitate-import-fast1-chaser: PASSED, 90% against greedy, random "
        "(import-fast1-chaser 95%, pass at 80% of it), its moves 75% of the time\n"
    )


def recordRuns(monkeypatch) -> list[TrainConfig]:
    """The warm-up runs the command asks for, run by nobody."""
    runs: list[TrainConfig] = []

    def curriculum(game, name, config):
        assert isinstance(game, ToyGame) and name  # the game --game names
        return type("Run", (), {"run": lambda self: runs.append(config)})()

    monkeypatch.setattr(warm_up, "Curriculum", curriculum)
    return runs


def test_the_command_line_makes_the_runners_network_then_the_chasers(monkeypatch):
    runs = recordRuns(monkeypatch)
    teachers = [arg for side in ToySide for arg in (f"--{side.value}-imitate-teacher", "greedy")]
    pools = [arg for side in ToySide for arg in (f"--{side.value}-pool", *POOL)]
    network = ["--actor-net", "gnn", "--actor-layers", "2", "--actor-hidden", "32"]
    cli.main([*GAME_OPTION, "--name", "warm1", *network, *teachers, *pools])
    assert [run.side for run in runs] == list(ToySide)
    assert runs[0].network == NetworkSpec.of(hidden=32, layers=2) and runs[0].imitate == ImitateConfig(teacher="greedy")
    runs.clear()
    cli.main([*GAME_OPTION, "--name", "p", "--side", "chaser", *teachers, *pools])
    assert [run.side for run in runs] == [ToySide.chaser]


def test_the_command_reads_a_config_file_as_the_other_commands_do(monkeypatch, tmp_path):
    runs = recordRuns(monkeypatch)
    file = tmp_path / "warm_up.toml"
    file.write_text(
        f'game = "{GAME_OPTION[1]}"\nname = "w"\nside = "chaser"\n'
        '[chaser.imitate]\nteacher = "oracle"\nmax-rounds = 4\n[runner]\npool = ["greedy", "random"]\n'
        "[actor]\nhidden = 32\n"
    )
    cli.main(["--config", str(file)])
    [run] = runs
    assert (run.side, run.imitate, run.network) == (
        ToySide.chaser,
        ImitateConfig("oracle", 4),
        NetworkSpec.of(hidden=32),
    )
    assert [opponent.spec for opponent in run.trainingOpponents] == list(POOL)


def test_the_command_line_hands_each_side_its_teacher_and_the_other_sides_pool(monkeypatch, tmp_path):
    runner = str(saveCheckpoint(tmp_path / "fast1" / "deploy" / "runner.pt", ToySide.runner))
    chaser = str(saveCheckpoint(tmp_path / "fast1" / "deploy" / "chaser.pt", ToySide.chaser))
    runs = recordRuns(monkeypatch)
    roles = ["--chaser-imitate-teacher", chaser, "--runner-pool", "greedy", runner]
    cli.main([*GAME_OPTION, "--name", "w2", "--side", "chaser", *roles])
    [run] = runs
    assert run.side == ToySide.chaser and run.imitate.teacher == chaser
    assert [opponent.spec for opponent in run.trainingOpponents] == ["greedy", runner]
