import logging

from whitechapel.core.game import Game
from whitechapel.core.population import Population
from whitechapel.train.league import match_seeds
from whitechapel.train.league.deployment import deploymentScores
from whitechapel.train.league.league_config import LeagueConfig
from whitechapel.train.league.matchmaker import Matchmaker
from whitechapel.train.league.models import Player, PoolVerdict, Role
from whitechapel.train.league.pool_games import PoolGames
from whitechapel.train.league.progress import pool
from whitechapel.train.matches.game_cell import GameCell
from whitechapel.train.matches.match_job import seatings
from whitechapel.train.matches.shared_games import SharedGames, decided

log = logging.getLogger(__name__)


class PoolJudge:
    """Each generation's verdict per population (doc/rl-review.md R6.4): did its
    main get better? Its new main (the candidate) and the best earlier main (the
    incumbent: the highest worst case, the deployment pick's rule) play the
    population's fixed pool on the same games, each pool player an equal share,
    by the paired rule; with no earlier main, the new main plays it alone by the
    precision rule. Its games are league matches (PoolGames). The verdict is
    recorded with its players before the first game, so a resumed generation
    judges the same pair and goes on from the games on record."""

    def __init__(self, config: LeagueConfig, game: Game, matchmaker: Matchmaker):
        self.config, self.game, self.matchmaker = config, game, matchmaker
        self.registry = matchmaker.registry

    def judge(self, generation: int, players: Population) -> PoolVerdict | None:
        """The generation's verdict for the population, made unless it is on
        record; None without a fixed pool to judge on."""
        fixed = pool(self.game, self.registry, players)
        if not fixed:
            return None
        verdict = self.registry.poolVerdicts.of(generation, players) or self._start(generation, players)
        if verdict.result is not None:
            return verdict
        judged = [self.registry.players.player(verdict.candidateId)]
        if verdict.incumbentId is not None:
            judged.append(self.registry.players.player(verdict.incumbentId))
        test = SharedGames(tuple(p.spec for p in judged), self._cells(generation, players, fixed))
        book = PoolGames(self.matchmaker, {p.spec: p for p in judged}, {o.spec: o for o in fixed})
        rule = self.config.poolRule if len(judged) == 2 else self.config.poolAloneRule
        [answer] = decided(book, [test], rule)
        against = f" and {judged[1].name}" if len(judged) == 2 else ""
        log.info(
            f"generation {generation}: {players.name} {judged[0].name}{against} on the fixed pool: {answer.line()}"
        )
        return self.registry.poolVerdicts.finish(verdict.id, answer)

    def _start(self, generation: int, players: Population) -> PoolVerdict:
        """The verdict to make: the generation's main, and the best main before it (if any)."""
        response = self.registry.generations.response(generation, players, Role.main)
        if response is None or response.championId is None:
            raise ValueError(f"generation {generation} has no {players.name} main to judge")
        scores = deploymentScores(self.registry, players)  # the best worst case first
        earlier = [s.player.id for s in scores if (s.player.generation or 0) < generation]
        return self.registry.poolVerdicts.start(generation, players, response.championId, next(iter(earlier), None))

    def _cells(self, generation: int, players: Population, fixed: list[Player]) -> tuple[GameCell, ...]:
        """Each pool player from each seating, on the generation's seeds for it."""
        ways = seatings(self.game, players)
        cells = []
        for o in fixed:
            for first in ways:
                cells.append(GameCell(o.spec, first, 1.0, match_seeds.poolSeed(generation, o.id, first=first)))
        return tuple(cells)
