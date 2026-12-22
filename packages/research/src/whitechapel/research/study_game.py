"""What a study plays, from its league's config: the game, the verdicts' rule,
the league's folder, its warm-up's rounds."""

import tomllib
from pathlib import Path

from whitechapel.core.game import Game
from whitechapel.core.game_registry import GAMES
from whitechapel.core.population import Population, populationsOf
from whitechapel.research.research_config import ResearchConfig
from whitechapel.train import paths
from whitechapel.train.curriculum.curriculum import Curriculum
from whitechapel.train.imitation import imitate
from whitechapel.train.imitation.round_record import RoundRecord
from whitechapel.train.league.league_config import LeagueConfig
from whitechapel.train.matches.paired_rule import PairedRule


def gameOf(config: ResearchConfig) -> Game:
    """The game the league's config names (its `game` key)."""
    table = tomllib.loads(Path(config.leagueConfig).read_text())
    return GAMES.load(str(table["game"]))


def poolRuleOf(config: ResearchConfig) -> PairedRule:
    """The league's rule for its generations' verdicts (its `pool-*` keys, fixed
    for a study), which a change's verdict plays by too: the same yardstick."""
    table = tomllib.loads(Path(config.leagueConfig).read_text())
    return PairedRule(
        int(table.get("pool-batch", LeagueConfig.poolBatch)),
        float(table.get("pool-margin", LeagueConfig.poolMargin)),
        int(table.get("pool-cap", LeagueConfig.poolCap)),
    )


def leagueFolder(config: ResearchConfig) -> Path:
    return paths.LEAGUES / config.league


def roundsOf(config: ResearchConfig, players: Population) -> list[RoundRecord]:
    """The warm-up rounds the population has finished (none without a warm-up, or once it is finished)."""
    if config.curriculum is None:
        return []
    return imitate.roundsOf(Curriculum.resultOf(config.curriculum, players)).records()


def warmingUp(config: ResearchConfig, game: Game) -> list[Population]:
    """The populations whose warm-up isn't finished yet."""
    if config.curriculum is None:
        return []
    return [p for p in populationsOf(game) if not Curriculum.resultOf(config.curriculum, p).exists()]
