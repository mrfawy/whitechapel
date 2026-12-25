"""The `traces` command (telemetry/traces.py): what a folder, a trace and a game
hold, as plain text, and a path it can't read said in one sentence."""

import random
from pathlib import Path

import pytest

from packages.telemetry.tests.drawn_games import drawnAndWon
from packages.telemetry.tests.toy_games import play, recorder
from thoth.telemetry.game_row import GameRow
from thoth.telemetry.trace import Trace
from thoth.telemetry.trace_files import decisionsFile, gamesFile, writeTrace
from thoth.telemetry.traces import main

SEEDS = (1, None, None, 7)  # the games of each trace: two seeds given, two drawn by the env


def written(base: Path, seed: int = 0) -> Trace:
    """A toy trace of four games, written at `base`."""
    recording = recorder()
    recording.trace.name = base.name
    rng = random.Random(seed)
    for game in SEEDS:
        play(recording, rng, game)
    writeTrace(recording.trace, base)
    return recording.trace


def output(capsys, *argv: str) -> list[str]:
    main(list(argv))
    return capsys.readouterr().out.splitlines()


def test_without_arguments_it_says_what_a_trace_is_and_how_to_use_it(capsys):
    text = "\n".join(output(capsys))
    assert text.startswith("usage: traces")
    assert "numbered from 0, in the order they finished" in text
    assert "whitechapel.ui" not in text  # the framework names no game's viewer


def test_a_folder_is_a_line_per_trace_below_it_sorted_by_path(tmp_path, capsys):
    first = written(tmp_path / "run-b" / "traces" / "eval-512")
    written(tmp_path / "run-a" / "traces" / "eval-512", seed=1)
    lines = output(capsys, str(tmp_path))
    assert lines[0].split() == ["trace", "game", "version", "games", "decisions", "wins"]
    assert [line.split()[0] for line in lines[1:3]] == ["run-a/traces/eval-512", "run-b/traces/eval-512"]
    runnerWins = sum(game.winner == "runner" for game in first.games)
    assert lines[2].split() == [
        "run-b/traces/eval-512",
        "toy",
        "1",
        "4",
        str(len(first.decisions)),
        "runner",
        f"{runnerWins},",
        "chaser",
        str(len(first.games) - runnerWins),
    ]
    assert lines[-1] == "2 traces"


def test_a_trace_is_its_header_and_a_line_per_game(tmp_path, capsys):
    trace = written(tmp_path / "eval-512")
    lines = output(capsys, str(tmp_path / "eval-512"))
    assert lines[:5] == ["trace      eval-512", "game       toy, version 1", "format     1", "games      4", lines[4]]
    assert lines[4].split() == ["decisions", str(len(trace.decisions))]
    assert lines[5].split() == ["players", "runner", "random", "4", "games"]
    assert lines[6].split() == ["chaser", "greedy", "4", "games"]
    assert lines[8].split() == ["game", "seed", "episode", "runner", "chaser", "winner", "decisions"]
    first = trace.games[0]
    length = len(trace.decisionsOf(first))
    assert lines[9].split() == ["0", "1", "full", "random", "greedy", first.winner, str(length)]
    assert lines[-1] == "4 games"


def test_either_file_of_a_trace_names_it(tmp_path, capsys):
    written(tmp_path / "eval-512")
    whole = output(capsys, str(tmp_path / "eval-512"))
    assert output(capsys, str(gamesFile(tmp_path / "eval-512"))) == whole
    assert output(capsys, str(decisionsFile(tmp_path / "eval-512"))) == whole


def test_the_filters_keep_the_games_won_by_a_side_or_played_by_a_spec(tmp_path, capsys):
    trace = written(tmp_path / "eval-512")
    chaser = [game for game in trace.games if game.winner == "chaser"]
    lines = output(capsys, str(tmp_path / "eval-512"), "--winner", "chaser")
    assert [line.split()[0] for line in lines[9:-2]] == [str(game.game) for game in chaser]
    assert lines[-1] == f"{len(chaser)} of 4 games"
    assert output(capsys, str(tmp_path / "eval-512"), "--player", "greed")[-1] == "4 of 4 games"
    assert output(capsys, str(tmp_path / "eval-512"), "--player", "heuristic")[-1] == "0 of 4 games"


def test_a_game_is_its_row_its_decisions_and_how_to_watch_it(tmp_path, capsys):
    trace = written(tmp_path / "eval-512")
    base = tmp_path / "eval-512"
    lines = output(capsys, str(base), "--game", "3")
    decisions = trace.decisionsOf(trace.games[3])
    assert lines[:2] == ["trace      eval-512", "game       3 of 4 (numbered from 0)"]
    assert lines[2:4] == ["seed       7", "episode    full"]
    header = lines.index("step  side    action")
    assert [line.split() for line in lines[header + 1 : header + 1 + len(decisions)]] == [
        [str(d.step), d.side, str(d.action)] for d in decisions
    ]
    assert lines[-1].split() == [
        str(decisions[-1].step),
        decisions[-1].side,
        str(decisions[-1].action),
    ]  # nothing after


def test_large_counts_have_thousands_separators(tmp_path, capsys):
    trace = written(tmp_path / "eval-512")
    many = Trace(trace.name, trace.game, trace.gameVersion)
    for number in range(1200):
        many.add(GameRow(trace.name, number, number, "full", {}, "runner"), [])
    writeTrace(many, tmp_path / "many")
    assert output(capsys, str(tmp_path / "many"))[3].split() == ["games", "1,200"]


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["nowhere"], "there is no folder or trace at nowhere"),
        (["{tmp}/eval-512", "--game", "4"], "trace eval-512 has 4 games, numbered from 0: there is no game 4"),
        (["{tmp}/notes.txt"], "{tmp}/notes.txt is not a trace: there is no {tmp}/notes.txt.games.parquet"),
        (["{tmp}", "--game", "0"], "{tmp} is a folder: --game, --winner and --player are for a trace"),
    ],
)
def test_a_path_or_game_it_cant_read_is_one_sentence_and_exit_code_1(tmp_path, capsys, argv, message):
    written(tmp_path / "eval-512")
    (tmp_path / "notes.txt").write_text("not a trace")
    with pytest.raises(SystemExit) as stopped:
        main([argument.format(tmp=tmp_path) for argument in argv])
    assert stopped.value.code == message.format(tmp=tmp_path)  # SystemExit with a message: printed, exit code 1


def test_the_draws_are_counted_apart_from_the_sides_wins_and_can_be_kept(tmp_path, capsys):
    writeTrace(drawnAndWon(), tmp_path / "eval-0")
    assert output(capsys, str(tmp_path))[1].split()[-6:] == ["cross", "1,", "nought", "0,", "draw", "1"]
    lines = output(capsys, str(tmp_path / "eval-0"))
    assert lines[8].split() == ["game", "seed", "episode", "cross", "nought", "winner", "decisions"]  # no "draw" side
    assert lines[9].split() == ["0", "5", "game", "ordered", "ordered", "draw", "9"]
    assert output(capsys, str(tmp_path / "eval-0"), "--winner", "draw")[-1] == "1 of 2 games"
