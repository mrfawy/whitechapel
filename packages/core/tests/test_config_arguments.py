"""A command's options from a TOML file (core/config_arguments.py)."""

import argparse
import datetime

import pytest

from thoth.core.config_arguments import configArguments, knownWithConfig, parsedTable, parseWithConfig


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="default")
    p.add_argument("--envs", type=int, default=4)
    p.add_argument("--rate", type=float, default=0.5)
    p.add_argument("--imports", nargs="*", default=[])
    p.add_argument("--exploiters", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--jack-net", default="gnn")
    p.add_argument("--jack-layers", type=int, default=None)
    return p


def write(tmp_path, text: str):
    path = tmp_path / "league.toml"
    path.write_text(text)
    return path


def test_a_table_becomes_the_flags_it_stands_for():
    table = {"name": "fast2", "main_budget": 200_000, "imports": ["a.pt", "b.pt"], "exploiters": False}
    flags = ["--name=fast2", "--main-budget=200000", "--imports", "a.pt", "b.pt", "--no-exploiters"]
    assert configArguments(table) == flags
    nested = {"jack": {"net": "gat", "layers": 2}, "on": True}
    assert configArguments(nested) == ["--jack-net=gat", "--jack-layers=2", "--on"]


def test_a_value_that_is_no_flag_value_is_refused():
    with pytest.raises(ValueError, match="when: datetime.date"):
        configArguments({"when": datetime.date(2026, 12, 2)})  # TOML has dates; no flag takes one
    with pytest.raises(ValueError, match="imports: "):
        configArguments({"imports": [datetime.date(2026, 12, 2)]})


def test_a_table_in_a_list_is_one_item_its_json_text():
    table = {"values": [{"net": "gnn", "layers": 2}, {"net": "mlp", "auxiliary": True}]}
    assert configArguments(table) == ["--values", '{"net": "gnn", "layers": 2}', '{"net": "mlp", "auxiliary": true}']


def test_the_file_sets_the_options_and_a_typed_flag_wins(tmp_path):
    path = write(tmp_path, 'name = "fast2"\nenvs = 3\nimports = ["a.pt"]\nexploiters = false\n[jack]\nlayers = 2\n')
    args = parseWithConfig(parser(), ["--config", str(path), "--envs", "2"])
    assert (args.name, args.envs, args.imports, args.exploiters) == ("fast2", 2, ["a.pt"], False)
    assert (args.jack_net, args.jack_layers, args.rate) == ("gnn", 2, 0.5)  # a key left out keeps its default
    assert args.config == path


def test_without_a_file_the_flags_alone_count():
    args = parseWithConfig(parser(), ["--envs", "2"])
    assert (args.name, args.envs, args.config) == ("default", 2, None)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("envs = 3\nbudgte = 5\n", "no such option: budgte"),
        ("env = 3\n", "no such option: env"),  # only the start of envs: a mistake, not envs
        ("envs = 'three'\n", "invalid int value"),
        ("envs = \n", "league.toml"),
    ],
)
def test_a_wrong_file_stops_the_command_and_says_why(tmp_path, capsys, text, message):
    path = write(tmp_path, text)
    with pytest.raises(SystemExit):
        parseWithConfig(parser(), ["--config", str(path)])
    assert message in capsys.readouterr().err


def test_a_missing_file_says_so(tmp_path, capsys):
    with pytest.raises(SystemExit):
        parseWithConfig(parser(), ["--config", str(tmp_path / "none.toml")])
    assert "none.toml" in capsys.readouterr().err


def test_the_known_options_come_from_the_file_and_the_typed_ones_win(tmp_path):
    config = write(tmp_path, 'name = "fast2"\nenvs = 7\nunknown = 1\n')
    finder = argparse.ArgumentParser(add_help=False)
    finder.add_argument("--name")
    finder.add_argument("--envs", type=int)
    known = knownWithConfig(finder, ["--config", str(config), "--envs", "2", "--other", "x"])
    assert (known.name, known.envs) == ("fast2", 2)  # the rest is left for the command's whole parser


def test_an_option_the_command_requires_may_be_in_the_file_or_typed(tmp_path):
    # make train passes only --config: the game is in the file (and found before the full parse)
    def requiring() -> argparse.ArgumentParser:
        p = argparse.ArgumentParser(add_help=False)
        p.add_argument("--game", required=True)
        p.add_argument("--envs", type=int, default=4)
        return p

    inFile = write(tmp_path, 'game = "a:B"\nenvs = 2\n')
    assert knownWithConfig(requiring(), ["--config", str(inFile)]).game == "a:B"
    assert parseWithConfig(requiring(), ["--config", str(inFile)]).game == "a:B"
    without = tmp_path / "other.toml"
    without.write_text("envs = 2\n")
    assert parseWithConfig(requiring(), ["--config", str(without), "--game", "c:D"]).game == "c:D"


def test_a_table_a_library_reads_is_parsed_with_its_mistakes_raised():
    assert parsedTable(parser(), {"envs": 2, "jack": {"layers": 3}}).envs == 2
    with pytest.raises(ValueError, match="no such key: budget"):
        parsedTable(parser(), {"budget": 3})
    with pytest.raises(ValueError, match="no such key: env"):  # only the start of envs
        parsedTable(parser(), {"env": 3})
    with pytest.raises(ValueError, match="invalid int value"):
        parsedTable(parser(), {"envs": "many"})
