"""A study end to end on the toy chase (research/): its constraints and its
benchmark's config, two tiny runs added with `queue add` whose budget the
constraints override, a runner taking them (each run in this process: the
launcher's process is the one stand-in), the keep rule judging each, and
`queue log` showing what was kept."""

from pathlib import Path

from thoth.research import paths, queue_command
from thoth.research.job_process import execute
from thoth.research.models import Job, JobState
from thoth.research.runner import Runner
from thoth.research.runner_settings import RunnerSettings
from thoth.research.study import Study
from thoth.train import paths as trainPaths

CONSTRAINTS = """eval-games = 4
[runner.ppo]
budget = 512
patience = 0
eval-every = 256
"""
BENCHMARK = """games = 8
seed = 5
[anchors]
runner = ["greedy", "random"]
chaser = ["random"]
"""
RUN = """game = "toy"
side = "runner"
run-label = "{label}"
episode = "short"
eval-games = 2
envs = 1
seed = {seed}
[runner.ppo]
budget = 4096
eval-every = 256
patience = 0
collect-steps = 256
buffer = 256
[runner.actor]
net = "mlp"
hidden = 8
"""


class InThisProcess:
    """Runs a claimed job at once, in this process, as its own process would (job_process.execute)."""

    def __call__(self, study: Study, job: Job):
        execute(study, job)
        return Ended()


class Ended:
    def poll(self) -> int:
        return 0


def written(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def test_two_runs_queued_are_taken_by_a_runner_judged_and_logged(tmp_path, capsys):
    written(paths.CONSTRAINTS / "toy" / "train_constraints.toml", CONSTRAINTS)
    written(paths.CONSTRAINTS / "toy" / "league_constraints.toml", "")
    written(trainPaths.BENCHMARKS / "toy.toml", BENCHMARK)
    first = written(tmp_path / "first.toml", RUN.format(label="first", seed=0))
    second = written(tmp_path / "second.toml", RUN.format(label="second", seed=1))
    queue_command.main(["--game", "toy", "add", str(first)])
    queue_command.main(["--game", "toy", "add", str(second), "--description", "another seed"])
    assert "added second: a run of 512 decisions" in capsys.readouterr().out  # the constraints' budget
    with Study.open("toy") as study:
        assert Runner(study, RunnerSettings(parallel=1, workers=1), InThisProcess()).run() == 2
        assert [job.state for job in study.queue.jobs()] == [JobState.done, JobState.done]
        assert all(job.decisions == 512 for job in study.queue.jobs())
        assert (study.setup.runsFolder / "first" / "last.pt").exists()
        assert list((study.setup.runsFolder / "first").glob("last.benchmark-toy-*.json"))  # its score, beside it
        ran = study.queue.job("first").table
        assert (ran["runner"]["ppo"]["budget"], ran["eval-games"]) == (512, 4)  # the config it ran with
    queue_command.main(["--game", "toy", "log"])
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].split()[:4] == ["#", "population", "job", "commit"] and lines[0].split()[-1] == "description"
    assert lines[1].split()[1:3] == ["runner", "first"] and lines[1].split()[-4:] == ["first", "kept", "512", "-"]
    assert lines[2].split()[1:3] == ["runner", "second"] and lines[2].endswith("another seed")
    assert lines[2].split()[-4] in ("kept", "discarded")
    queue_command.main(["--game", "toy", "list"])
    listing = capsys.readouterr().out
    assert "1,024 decisions spent" in listing and "runner " in listing
