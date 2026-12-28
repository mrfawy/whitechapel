from pathlib import Path

from torch.utils.tensorboard import SummaryWriter

from thoth.core.game import Game
from thoth.core.seats import populations
from thoth.core.side import Side
from thoth.train.league.hardest_to_beat import worstCase
from thoth.train.league.league_ratings import LeagueRatings
from thoth.train.league.match_totals import MatchTotals
from thoth.train.league.models import PlayerKind, Role
from thoth.train.league.progress import pool, strength
from thoth.train.league.progress_plots import progressFigures
from thoth.train.league.registry import Registry


class LeagueCurves:
    """The league's TensorBoard curves (training/logs/tb/league-<name>/) of a
    league of `game`, one point per generation. A context manager: the writer
    closes at the end. A worst case counts the opponents of `minGames` games
    or more (hardest_to_beat.py)."""

    def __init__(self, game: Game, folder: Path, minGames: int, *, plots: bool = True):
        self.game, self.minGames = game, minGames
        self.sides = populations(game)  # both sides, or a symmetric game's one population
        self.writer = SummaryWriter(str(folder))
        self.plots = plots  # the progress plots as images, besides the scalars

    def __enter__(self) -> "LeagueCurves":
        return self

    def __exit__(self, *exception) -> None:
        self.writer.close()

    def record(self, registry: Registry, generation: int) -> None:
        """The curves at the end of `generation`, from its ratings and matches."""
        g, w = generation, self.writer
        totals = MatchTotals(registry.matches.all())
        ratings = LeagueRatings.of(registry, self.sides[0])
        for side in self.sides:
            self._population(registry, g, side, ratings)
            self._trainingRates(registry, g, side)
            self._main(registry, g, side, ratings, totals)
            point = strength(self.game, registry, totals, self._latest(registry, side, Role.main))
            if point.games:  # the fixed pool: the other side's pool
                w.add_scalar(f"strength/{side.value}_main", point.rate, g)
            self._exploiters(registry, g, side)
        if self.plots:  # TensorBoard's images, a slider per generation
            for name, figure in progressFigures(self.game, registry, self.minGames).items():
                w.add_figure(f"progress/{name}", figure, g)
        w.flush()

    def _population(self, registry: Registry, g: int, side: Side, ratings: LeagueRatings) -> None:
        """The side's population, and each bot's rating."""
        w, members = self.writer, registry.population.players(side)
        w.add_scalar(f"league/{side.value}_population", len(members), g)
        for p in members:
            rating = ratings.rating(p)
            if p.kind == PlayerKind.bot and rating is not None:
                w.add_scalar(f"bots/{side.value}_{p.name}_rating", rating.value, g)

    def _trainingRates(self, registry: Registry, g: int, side: Side) -> None:
        """Each role's run of the generation: its last evaluation, and a random player's in its place."""
        for role in Role:
            response = registry.generations.response(g, side, role)
            if response is not None and response.run is not None:
                self.writer.add_scalar(f"train/{side.value}_{role.tag}_rate", response.lastRate, g)
                self.writer.add_scalar(f"train/{side.value}_{role.tag}_random_rate", response.randomRate, g)

    def _main(self, registry: Registry, g: int, side: Side, ratings: LeagueRatings, totals: MatchTotals) -> None:
        """The side's latest main: its rating, its worst case, and its rate
        against each bot of its fixed pool (the yardstick)."""
        w, main = self.writer, self._latest(registry, side, Role.main)
        rating = ratings.rating(main)
        if rating is not None:
            w.add_scalar(f"main/{side.value}_rating", rating.value, g)
        score = worstCase(totals, main, self.minGames)
        if score is not None:
            w.add_scalar(f"main/{side.value}_worst_case", score.worstCase, g)
        for opponent in pool(self.game, registry, side):
            rate = totals.rate(main.id, opponent.id)
            if opponent.kind == PlayerKind.bot and rate is not None:  # comparable whatever the population holds
                w.add_scalar(f"yardstick/{side.value}_vs_{opponent.name}", rate, g)

    def _exploiters(self, registry: Registry, g: int, side: Side) -> None:
        """How exploitable the main is: the main exploiter's probe and check
        against it, next to its own side's players' rate against it, and
        how many runs it has taken."""
        w = self.writer
        response = registry.generations.response(g, side, Role.exploiter)
        verdict = registry.generations.verdict(response.id) if response is not None else None
        if response is not None and verdict is not None and verdict.checkRate is not None:
            w.add_scalar(f"exploit/{side.value}_main_exploiter_check", verdict.checkRate, g)
            if verdict.sideRate is not None:
                w.add_scalar(f"exploit/{side.value}_side_vs_main", verdict.sideRate, g)
            if verdict.probeRate is not None:
                w.add_scalar(f"exploit/{side.value}_main_exploiter_probe", verdict.probeRate, g)
            w.add_scalar(f"exploit/{side.value}_main_exploiter_exploited", float(bool(verdict.exploited)), g)
            runs = registry.generations.runsSinceReset(side, Role.exploiter, g)
            w.add_scalar(f"exploit/{side.value}_main_exploiter_runs", runs, g)

    @staticmethod
    def _latest(registry: Registry, side: Side, role: Role):
        champion = registry.population.latestChampion(side, role)
        if champion is None:
            raise ValueError(f"no {side.value} {role.value} has joined yet")
        return champion
