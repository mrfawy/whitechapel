"""The benchmark command (research/benchmark_command.py): agents measured on the
version the harness names, with a baseline; a proposal from the study's log;
a promotion written as the next version, the kept best measured on it."""

from pathlib import Path

import pytest

from packages.research.tests.study_parts import attempted, scored
from thoth.agents.checkpoint import Checkpoint
from thoth.agents.networks import NetworkSpec
from thoth.research import benchmark_command, paths
from thoth.research.study import Study
from thoth.train import paths as trainPaths
from thoth.train.benchmark.benchmark import Benchmark
from toychase.tictactoe_side import TicTacToeSide
from toychase.toy import TICTACTOE

CROSS = TicTacToeSide.cross


@pytest.fixture(autouse=True)
def tictactoeStudyFiles():
    paths.HARNESSES.mkdir(parents=True)
    length = "[run]\nbudget = 512\npatience = 0\neval-every = 256\neval-games = 4\n"  # study_parts' runs'
    (paths.HARNESSES / "tictactoe.toml").write_text(f'game = "tictactoe"\npromote-at = 0.8\n{length}')
    (trainPaths.BENCHMARKS / "tictactoe").mkdir(parents=True)
    (trainPaths.BENCHMARKS / "tictactoe" / "v1.toml").write_text('games = 4\n[cross]\npool = ["random"]\n')


def test_agents_are_measured_on_the_harnesss_version_with_their_difference_from_a_baseline(capsys):
    benchmark_command.main(
        ["--game", "tictactoe", "random", "--side", "nought", "--baseline", "random", "--workers", "1"]
    )
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("random as nought on v1: ") and "worst random" in out[0]
    assert out[1].startswith("  +0.0 ±") and out[1].endswith(" from random")  # the same games, the same score
    with pytest.raises(SystemExit, match="random is a bot: say the side it plays with --side"):
        benchmark_command.main(["--game", "tictactoe", "random"])


def test_propose_reads_the_studys_log_and_writes_nothing(capsys):
    with Study.open("tictactoe") as study:
        ruler = study.setup.ruler(1)
        scored(ruler, "random", CROSS, 0.5)
        strong = attempted(study, ruler, "strong", 0.9, CROSS)
        scored(ruler, strong.agent, CROSS, 0.9, fresh=True)
    benchmark_command.main(["--game", "tictactoe", "propose"])
    out = capsys.readouterr().out
    assert "cross: a promotion is due" in out and f"promote --add {strong.agent}" in out
    assert not Benchmark.path("tictactoe", 2).exists()


def test_promote_writes_the_next_version_and_measures_the_kept_best_on_it(capsys):
    with Study.open("tictactoe") as study:
        strong = attempted(study, study.setup.ruler(1), "strong", 0.9, CROSS)
    Checkpoint.new(TICTACTOE, CROSS, NetworkSpec.of("mlp", hidden=8), {}).save(Path(strong.agent))
    benchmark_command.main(["--game", "tictactoe", "promote", "--add", strong.agent, "--workers", "1"])
    out = capsys.readouterr().out.splitlines()
    assert out[0] == f"wrote {Benchmark.path('tictactoe', 2)}"
    assert out[1].startswith(f"cross's kept best, {strong.agent}: ")  # measured on the new version
    assert out[2].startswith("the study measures on it once its harness names it: benchmark = 2")
    assert [member.spec for member in Benchmark.load(TICTACTOE, 2).pools["cross"]] == ["random", strong.agent]
    assert Path(strong.agent).with_name("last.benchmark-tictactoe-v2.json").exists()
