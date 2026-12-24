"""The `probe` command (probes/probe_command.py): the probes listed, one run on
a trace or on every trace below a folder, a config's active probes, and what it
can't do said in one sentence."""

import pytest

from packages.probes.tests.toy_traces import network, recorded
from whitechapel.probes.moved_result import MovedResult
from whitechapel.probes.probe_command import main
from whitechapel.telemetry.probe_registry import PROBES
from whitechapel.telemetry.result_files import readResult, resultPath
from whitechapel.toy.toy_side import ToySide

REGISTERED = ", ".join(PROBES.names())
IN_FILE = "and the settings in the file's tables"
MISSING = "[Errno 2] No such file or directory: '{tmp}/missing.toml'"


def output(capsys, *argv: str) -> list[str]:
    main(list(argv))
    return capsys.readouterr().out.splitlines()


def run(tmp_path, decisions: int = 2) -> str:
    """A run's folder with the trace of an evaluation: its runner's network, its own start."""
    path = tmp_path / "run" / "evaluations" / f"{decisions}.pt"
    runner = network(path, ToySide.runner, start=str(path))
    games = [{ToySide.runner: runner, ToySide.chaser: "random"}, {ToySide.runner: runner, ToySide.chaser: "greedy"}]
    recorded(tmp_path / "run" / "traces" / f"eval-{decisions}", games)
    return runner


def test_without_arguments_it_says_what_a_probe_is_and_lists_the_probes(capsys):
    text = "\n".join(output(capsys))
    assert text.startswith("usage: probe")
    assert "never plays new games" in text and "make probe PROBE=<name> TRACE=<folder or trace>" in text
    assert "  kinds\n      How many decisions of each kind each side makes per game" in text
    assert "--players  default random  the players compared with the learner" in text


def test_on_a_trace_it_prints_the_answer_and_saves_it_beside_the_trace(tmp_path, capsys):
    run(tmp_path)
    base = tmp_path / "run" / "traces" / "eval-2"
    lines = output(capsys, "moved", str(base))
    saved = resultPath(base, "moved")
    result = readResult(saved)
    assert isinstance(result, MovedResult)
    assert lines[:4] == ["probe  moved", f"trace  {base}", "game   toy, version 1", f"saved  {saved}"]
    assert lines[5] == result.text()
    assert [line.split()[0] for line in lines[7:]] == ["positions", "changed", "klFromStart", "entropy"]
    assert lines[7].split() == ["positions", str(result.positions)]
    assert lines[8].split() == ["changed", "0"]


def test_a_setting_is_typed_after_the_path(tmp_path, capsys):
    runner = run(tmp_path)
    base = tmp_path / "run" / "traces" / "eval-2"
    lines = output(capsys, "agreement", str(base), "--players", "greedy", runner)
    assert f"settings  players greedy {runner}" in lines
    assert readResult(resultPath(base, "agreement")).numbers()[runner] == 1.0


def test_on_a_folder_it_prints_a_line_of_numbers_per_trace(tmp_path, capsys):
    run(tmp_path, 2)
    run(tmp_path, 10)
    lines = output(capsys, "moved", str(tmp_path))
    assert lines[0].split() == ["trace", "positions", "changed", "klFromStart", "entropy"]
    assert [line.split()[0] for line in lines[1:3]] == ["run/traces/eval-2", "run/traces/eval-10"]
    assert lines[-1] == "moved: 2 traces, each result in its folder's probes/moved/"
    assert resultPath(tmp_path / "run" / "traces" / "eval-10", "moved").is_file()


def test_on_a_folder_a_trace_the_probe_cant_answer_is_said_and_the_others_run(tmp_path, capsys):
    run(tmp_path)
    recorded(tmp_path / "bots" / "eval-0", [{ToySide.runner: "random", ToySide.chaser: "greedy"}])
    lines = output(capsys, "moved", str(tmp_path))
    assert lines[1].split()[0] == "run/traces/eval-2"
    assert lines[-1] == "refused: bots/eval-0: trace eval-0 has no learner: " + (
        "both sides have one player in every game, both or neither are checkpoints, "
        "and neither is the trace's evaluation's network"
    )


def test_with_a_config_it_runs_the_files_active_probes(tmp_path, capsys):
    run(tmp_path)
    config = tmp_path / "probes.toml"
    config.write_text('[probes]\nactive = ["kinds", "agreement"]\n\n[probes.agreement]\nplayers = ["greedy"]\n')
    lines = output(capsys, "--config", str(config), str(tmp_path / "run"))
    assert lines[0].split() == ["trace", "runner:move", "chaser:move"]
    kinds = lines.index("kinds: 1 trace, each result in its folder's probes/kinds/")
    assert lines[kinds + 2].split() == ["trace", "greedy"]
    assert resultPath(tmp_path / "run" / "traces" / "eval-2", "agreement").is_file()


def test_an_unknown_probe_is_one_sentence_naming_the_registered_ones(tmp_path):
    with pytest.raises(SystemExit) as stopped:
        main(["nope", str(tmp_path)])
    assert stopped.value.code == f"no probe 'nope'; the registered ones are {REGISTERED}"


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["kinds"], "give a probe's name and a folder or trace (the registered probes: " + REGISTERED + ")"),
        (["kinds", "nowhere"], "there is no folder or trace at nowhere"),
        (["kinds", "{tmp}", "--games", "3"], "probe kinds has no setting games (it has no settings)"),
        (["--config", "{tmp}/probes.toml", "kinds", "{tmp}"], "with --config, give one folder or trace, " + IN_FILE),
        (["--config", "{tmp}/missing.toml", "{tmp}"], "{tmp}/missing.toml: " + MISSING),
    ],
)
def test_what_it_cant_do_is_one_sentence_and_exit_code_1(tmp_path, argv, message):
    (tmp_path / "probes.toml").write_text('[probes]\nactive = ["kinds"]\n')
    with pytest.raises(SystemExit) as stopped:
        main([argument.format(tmp=tmp_path) for argument in argv])
    assert stopped.value.code == message.format(tmp=tmp_path)  # SystemExit with a message: printed, exit code 1
