import argparse
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from thoth.core.config_arguments import parsedTable
from thoth.core.config_options import addOptions, optionsOf
from thoth.core.option import option
from thoth.research import paths
from thoth.research.league_rules import LeagueRules
from thoth.research.run_length import RunLength

RUN, LEAGUE = "run", "league"  # the harness's tables


@dataclass(frozen=True)
class Harness:
    """What is fixed in a game's study, written by a person and not changed
    by the crew (packages/train/config/research/<game>.toml): the game, the
    benchmark version every score is measured on, every run's length
    (`[run]`, RunLength), the decisions the study may spend in all, and the
    outer loop's rules: when a league starts and how long it runs
    (`[league]`, LeagueRules), and the kept best's mean above which a
    promotion of the benchmark is proposed."""

    game: str = option(default="", helpText="the game the study trains, by the name it registers")
    benchmark: int = option(default=1, helpText="the benchmark version every score of the study is measured on")
    totalBudget: int = option(default=0, helpText="the decisions the study may spend in all (0: none set)")
    promoteAt: float = option(
        default=0.8, helpText="the kept best's mean on the benchmark above which a promotion is proposed"
    )
    run: RunLength = field(default_factory=RunLength)
    league: LeagueRules = field(default_factory=LeagueRules)

    @classmethod
    def load(cls, path: Path) -> "Harness":
        """The harness `path` holds (a key it hasn't got, a bad value: ValueError)."""
        try:
            table = tomllib.loads(path.read_text())
        except (OSError, tomllib.TOMLDecodeError) as e:
            raise ValueError(f"{path}: {e}") from e
        parser = argparse.ArgumentParser(prog=str(path))
        addOptions(parser, cls)
        addOptions(parser, RunLength, prefix=RUN)
        addOptions(parser, LeagueRules, prefix=LEAGUE)
        args = parsedTable(parser, table)
        harness = cls(
            run=RunLength(**optionsOf(RunLength, args, prefix=RUN)),
            league=LeagueRules(**optionsOf(LeagueRules, args, prefix=LEAGUE)),
            **optionsOf(cls, args),
        )
        if not harness.game:
            raise ValueError(f"{path}: a harness names its game")
        return harness

    @classmethod
    def forGame(cls, game: str) -> "Harness":
        """The game's harness, packages/train/config/research/<game>.toml."""
        path = paths.HARNESSES / f"{game}.toml"
        harness = cls.load(path)
        if harness.game != game:
            raise ValueError(f"{path} is {harness.game}'s harness, not {game}'s")
        return harness
