"""A config dataclass's options (core/option.py, core/config_options.py): declared
once on the fields, added to a parser, read back as the config's values."""

import argparse
from dataclasses import dataclass, replace
from enum import Enum

import pytest

from whitechapel.core.config_options import addOptions, optionFields, optionsOf
from whitechapel.core.option import option


@dataclass(frozen=True)
class Settings:
    name: str  # not an option: the command sets it its own way
    evalGames: int = option(default=20, helpText="games per match")
    shareOfMix: float = option(default=0.5, helpText="of the {side}'s games against the {opponent}'s mix")
    fullBudget: bool = option(default=False, helpText="train the whole budget")
    checkpoint: str | None = option(default=None, helpText="start from this checkpoint")
    pool: tuple[str, ...] = option(default=(), helpText="the {side}'s fixed pool")


def parsed(argv: list[str], **kwargs) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    addOptions(parser, Settings, **kwargs)
    return parser.parse_args(argv)


def test_only_the_option_fields_are_options_named_after_the_field():
    assert [f.name for f in optionFields(Settings)] == ["evalGames", "shareOfMix", "fullBudget", "checkpoint", "pool"]
    args = parsed(["--eval-games", "40", "--full-budget", "--checkpoint", "a.pt", "--pool", "x", "y"])
    assert optionsOf(Settings, args) == {
        "evalGames": 40,
        "shareOfMix": 0.5,
        "fullBudget": True,
        "checkpoint": "a.pt",
        "pool": ("x", "y"),  # a tuple field gets a tuple
    }
    assert Settings(name="s", **optionsOf(Settings, parsed([]))) == Settings(name="s")  # the defaults, unchanged


def test_a_prefix_puts_the_options_in_a_sides_table_and_names_fill_the_help():
    parser = argparse.ArgumentParser()
    addOptions(parser, Settings, prefix="police", side="police", opponent="jack")
    args = parser.parse_args(["--police-eval-games", "7", "--no-police-full-budget"])
    assert optionsOf(Settings, args, prefix="police")["evalGames"] == 7
    assert "of the police's games against the jack's mix" in parser.format_help()


def test_argparse_checks_every_value():
    with pytest.raises(SystemExit):
        parsed(["--eval-games", "many"])


def test_an_option_needs_a_default():
    @dataclass(frozen=True)
    class Required:
        games: int = option(helpText="no default")

    with pytest.raises(ValueError, match="option games has no default"):
        addOptions(argparse.ArgumentParser(), Required)
    assert replace(Settings(name="s"), evalGames=1).evalGames == 1  # still a plain dataclass


class Kind(str, Enum):
    flat = "flat"
    graph = "graph"


@dataclass(frozen=True)
class Shape:
    kind: Kind | None = option(default=None, helpText="the {role}'s kind")
    width: int = option(default=64, helpText="the {role}'s width")


def test_an_enum_option_offers_its_values_and_gives_the_enum():
    parser = argparse.ArgumentParser()
    addOptions(parser, Shape, prefix="actor", role="actor")
    assert optionsOf(Shape, parser.parse_args(["--actor-kind", "graph"]), prefix="actor")["kind"] is Kind.graph
    assert "{flat,graph}" in parser.format_help()
    with pytest.raises(SystemExit):
        parser.parse_args(["--actor-kind", "tree"])


def test_many_values_per_option_make_a_grid():
    parser = argparse.ArgumentParser()
    addOptions(parser, Shape, prefix="critic", many=True, role="critic")
    args = parser.parse_args(["--critic-width", "64", "256"])
    assert optionsOf(Shape, args, prefix="critic", many=True) == {"kind": [None], "width": [64, 256]}
