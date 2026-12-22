"""The warm-up (train/curriculum/, doc/rl-review.md R6.6): per population, a new
network copies its teacher, from its games against its opponents' pool."""

from pathlib import Path

import pytest

from whitechapel.agents.checkpoint import Checkpoint
from whitechapel.agents.networks import NetworkSpec
from whitechapel.core.population import Population
from whitechapel.toy.toy import CHASERS, GAME, GAME_OPTION, RUNNERS
from whitechapel.toy.toy_game import ToyGame
from whitechapel.train.curriculum import __main__ as cli
from whitechapel.train.curriculum import warm_up
from whitechapel.train.curriculum.curriculum import Curriculum
from whitechapel.train.curriculum.progress import warmupProgress
from whitechapel.train.curriculum.stages import warmUpStage
from whitechapel.train.imitation.imitation_result import ImitationResult
from whitechapel.train.imitation.imitation_task import ImitationTask
from whitechapel.train.population_roles import PopulationRoles

SMALL = NetworkSpec.of(hidden=8, layers=1)
POPULATIONS = (RUNNERS, CHASERS)
# each population copies its greedy bot, from its games against its opponents' pool
ROLES = {p.name: PopulationRoles(teacher="greedy", pool=("greedy", "random")) for p in POPULATIONS}
WARM_UP = {p: warmUpStage(GAME, p, ROLES) for p in POPULATIONS}


def saveCheckpoint(path: Path, players: Population) -> Path:
    """A small network with random weights, as an earlier league's pick."""
    Checkpoint.new(GAME, players, SMALL, {"run": path.parent.name}).save(path)
    return path


class FakeImitator:
    """Stands in for imitate.run: saves a new network at `out` and reports `rate`."""

    def __init__(self, rate: float = 0.5, teacherRate: float = 0.5):
        self.rate, self.teacherRate = rate, teacherRate
        self.calls: list[tuple[str, Population, NetworkSpec, int]] = []

    def __call__(self, game, task: ImitationTask, out: Path):
        stage = task.stage
        self.calls.append((stage.name, task.population, task.network, task.seed))
        Checkpoint.new(game, task.population, task.network, {"stage": stage.name}).save(out)
        return ImitationResult(self.rate, self.teacherRate, 0.75, stage.passShare)


def warmUp(tmp_path: Path, imitator: FakeImitator, players: Population = RUNNERS) -> Curriculum:
    task = ImitationTask(WARM_UP[players], players, SMALL, 4)
    return Curriculum(GAME, "warm", task, imitator=imitator, root=tmp_path / "curricula")


def recordingRuns(monkeypatch) -> list:
    """The warm-ups the command makes, recorded instead of run."""
    runs = []
    monkeypatch.setattr(warm_up, "Curriculum", lambda *a, **k: type("Run", (), {"run": lambda self: runs.append(a)})())
    return runs


def test_the_warm_up_leaves_the_copy_and_its_verdict_for_the_league(tmp_path):
    imitator = FakeImitator(rate=0.3, teacherRate=0.45)
    c = warmUp(tmp_path, imitator)
    result = c.run()
    expected = tmp_path / "curricula" / "warm" / "player.runner.pt"
    assert result == expected == Curriculum.resultOf("warm", RUNNERS, c.dir.parent)
    assert imitator.calls == [("imitate-greedy", RUNNERS, SMALL, 4)]
    assert Checkpoint.load(result).meta["stage"] == "imitate-greedy"
    assert c.verdictPath().read_text() == (
        "imitate-greedy: not passed, 30% against greedy, random (greedy 45%, pass at 80% of it), "
        "its moves 75% of the time\n"
    )


def test_a_population_whose_network_is_there_is_never_trained_again(tmp_path):
    imitator = FakeImitator()
    warmUp(tmp_path, imitator).run()
    warmUp(tmp_path, imitator).run()
    assert len(imitator.calls) == 1
    # a running league's warm-up, whatever made it, keeps its base networks
    earlier = saveCheckpoint(tmp_path / "curricula" / "warm" / "player.chaser.pt", CHASERS)
    warmUp(tmp_path, imitator, CHASERS).run()
    assert len(imitator.calls) == 1 and Checkpoint.load(earlier).meta["run"] == "warm"


def test_the_warm_up_progress_says_which_populations_are_done(tmp_path):
    warmUp(tmp_path, FakeImitator(rate=0.5, teacherRate=0.5)).run()
    lines = warmupProgress(POPULATIONS, tmp_path / "curricula")
    assert lines[:2] == ["warm-up warm:", "  player.runner: done"] and lines[2].startswith("    imitate-greedy: PASSED")
    assert lines[3:] == ["  player.chaser: not yet"]


def test_the_command_line_makes_the_runners_network_then_the_chasers(monkeypatch):
    runs = recordingRuns(monkeypatch)
    roles = [f"--{p.name.replace('.', '-')}-{role}" for p in POPULATIONS for role in ("teacher", "pool")]
    given = [arg for flag in roles for arg in (flag, "greedy", *(("random",) if flag.endswith("pool") else ()))]
    network = ["--actor-net", "gnn", "--actor-layers", "2", "--actor-hidden", "32"]
    cli.main([*GAME_OPTION, "--name", "warm1", *network, *given])
    assert all(isinstance(r[0], ToyGame) for r in runs)  # the game --game names
    assert [(r[1], r[2].population, r[2].stage) for r in runs] == [("warm1", p, WARM_UP[p]) for p in POPULATIONS]
    assert runs[0][2].network == NetworkSpec.of(hidden=32, layers=2)
    runs.clear()
    cli.main([*GAME_OPTION, "--name", "p", "--population", "player.chaser", *given])
    assert [r[2].population for r in runs] == [CHASERS]


def test_the_command_reads_a_config_file_as_the_other_commands_do(monkeypatch, tmp_path):
    runs = recordingRuns(monkeypatch)
    file = tmp_path / "warm_up.toml"
    file.write_text(
        f'game = "{GAME_OPTION[1]}"\nname = "w"\npopulation = "player.chaser"\n'
        '[player.chaser]\nteacher = "greedy"\n[player.runner]\npool = ["greedy", "random"]\n[actor]\nhidden = 32\n'
    )
    cli.main(["--config", str(file)])
    [(_, name, task)] = runs
    expected = ("w", CHASERS, WARM_UP[CHASERS], NetworkSpec.of(hidden=32))
    assert (name, task.population, task.stage, task.network) == expected


def test_the_command_line_hands_each_population_its_teacher_and_its_opponents_pool(monkeypatch, tmp_path):
    runner = str(saveCheckpoint(tmp_path / "fast1" / "deploy" / "player.runner.pt", RUNNERS))
    chaser = str(saveCheckpoint(tmp_path / "fast1" / "deploy" / "player.chaser.pt", CHASERS))
    runs = recordingRuns(monkeypatch)
    roles = ["--player-chaser-teacher", chaser, "--player-runner-pool", "greedy", runner]
    cli.main([*GAME_OPTION, "--name", "w2", "--population", "player.chaser", *roles])
    [(_, _, task)] = runs
    assert task.population == CHASERS and (task.stage.teacher, task.stage.opponents) == (chaser, ("greedy", runner))


def test_a_population_copies_its_teacher_from_its_games_against_its_opponents_pool():
    roles = {
        "player.runner": PopulationRoles(pool=("greedy", "training/leagues/fast1/deploy/runner.pt")),
        "player.chaser": PopulationRoles(teacher="fast1/deploy/chaser.pt"),
    }
    chaser = warmUpStage(GAME, CHASERS, roles)
    assert (chaser.name, chaser.teacher) == ("imitate-import-fast1-chaser", "fast1/deploy/chaser.pt")
    assert chaser.opponents == ("greedy", "training/leagues/fast1/deploy/runner.pt")
    recording = GAME.warmUp(CHASERS.seats[0])  # how much the game says to record
    assert (chaser.decisions, chaser.keep) == (recording.decisions, recording.keep)
    assert chaser.maxRounds == 1  # from the teacher's own games (behavioural cloning)


def test_a_teacher_that_sees_more_is_copied_over_its_rounds_on_the_new_networks_own_games():
    roles = {
        "player.runner": PopulationRoles(pool=("greedy",)),
        "player.chaser": PopulationRoles(teacher="oracle", teacherMaxRounds=4),
    }
    assert warmUpStage(GAME, CHASERS, roles).maxRounds == 4


def test_a_warm_up_needs_the_populations_teacher_and_its_opponents_pool():
    with pytest.raises(ValueError, match=r"needs a player.chaser teacher: set teacher in the \[player.chaser\] table"):
        warmUpStage(GAME, CHASERS, {"player.runner": PopulationRoles(pool=("greedy",))})
    with pytest.raises(ValueError, match=r"set pool in the \[player.runner\] table"):
        warmUpStage(GAME, CHASERS, {"player.chaser": PopulationRoles(teacher="greedy")})


def test_the_verdict_names_an_imported_teacher_by_its_league(tmp_path):
    roles = {**ROLES, "player.chaser": PopulationRoles(teacher="training/leagues/fast1/deploy/chaser.pt")}
    stage = warmUpStage(GAME, CHASERS, roles)
    imitator = FakeImitator(0.9, 0.95)
    task = ImitationTask(stage, CHASERS, SMALL, 0)
    c = Curriculum(GAME, "w2", task, imitator=imitator, root=tmp_path / "curricula")
    c.run()
    assert c.verdictPath().read_text() == (
        "imitate-import-fast1-chaser: PASSED, 90% against greedy, random "
        "(import-fast1-chaser 95%, pass at 80% of it), its moves 75% of the time\n"
    )
