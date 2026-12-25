from pathlib import Path

from torch.utils.tensorboard import SummaryWriter

from thoth.core.game import Game
from thoth.core.seats import populations
from thoth.core.side import Side
from thoth.train.league.equilibrium import Equilibrium
from thoth.train.league.match_totals import MatchTotals
from thoth.train.league.meta_game import MetaGame
from thoth.train.league.mixes import inMix
from thoth.train.league.models import PlayerKind, Role
from thoth.train.league.progress import exploitability, strength
from thoth.train.league.progress_plots import progressFigures
from thoth.train.league.registry import Registry


class LeagueCurves:
    """The league's TensorBoard curves (training/logs/tb/league-<name>/) of a
    league of `game`, one point per generation. A context manager: the writer
    closes at the end."""

    def __init__(self, game: Game, folder: Path, *, plots: bool = True):
        self.game = game
        self.sides = populations(game)  # both sides, or a symmetric game's one population
        self.writer = SummaryWriter(str(folder))
        self.plots = plots  # the progress plots as images, besides the scalars

    def __enter__(self) -> "LeagueCurves":
        return self

    def __exit__(self, *exception) -> None:
        self.writer.close()

    def record(self, registry: Registry, generation: int, equilibrium: Equilibrium, table: MetaGame) -> None:
        """The curves at the end of `generation`, from its equilibrium and table."""
        g, w = generation, self.writer
        gains, exploits = self._gains(registry, g, table)
        totals = MatchTotals(registry.matches.all())
        w.add_scalar("league/value", equilibrium.value, g)
        for side in self.sides:
            self._population(registry, g, side, equilibrium)
            self._trainingRates(registry, g, side)
            self._main(registry, g, side, equilibrium, table)
            if side in gains:
                w.add_scalar(f"psro/{side.value}_main_gain", gains[side], g)
            if exploits[side] is not None:
                w.add_scalar(f"psro/{side.value}_exploitability", exploits[side], g)
            point = strength(self.game, registry, totals, self._latest(registry, side, Role.main))
            if point.games:  # the fixed pool: the other side's pool
                w.add_scalar(f"strength/{side.value}_main", point.rate, g)
            self._exploiters(registry, g, side)
        nashConv = _nashConv(gains, exploits)
        if nashConv is not None:
            w.add_scalar("psro/nash_conv", nashConv, g)
        if self.plots:  # TensorBoard's images, a slider per generation
            for name, figure in progressFigures(self.game, registry).items():
                w.add_figure(f"progress/{name}", figure, g)
        w.flush()

    def _gains(self, registry: Registry, g: int, table: MetaGame) -> tuple[dict[Side, float], dict[Side, float | None]]:
        """Each new main's gain on the mix it trained against (half its games; none
        without a start mix), and PSRO's exploitability: each league exploiter's,
        a pure best response's, gain on that mix."""
        startMix = registry.generations.startMix(g)
        sides = self.sides
        gains = (
            {side: table.gain(self._latest(registry, side, Role.main), startMix) for side in sides} if startMix else {}
        )
        row = next((r[1:] for r in exploitability(self.game, registry) if r[0] == g), (None,) * len(sides))
        return gains, dict(zip(sides, row, strict=True))

    def _population(self, registry: Registry, g: int, side: Side, equilibrium: Equilibrium) -> None:
        """The side's population and its support (players in the mix), and each bot's rating."""
        w, members = self.writer, registry.population.players(side)
        w.add_scalar(f"league/{side.value}_population", len(members), g)
        support = sum(1 for p in members if inMix(equilibrium.weights[side.value][p.id]))
        w.add_scalar(f"league/{side.value}_support", support, g)
        for p in members:
            if p.kind == PlayerKind.bot:
                w.add_scalar(f"bots/{side.value}_{p.name}_rating", equilibrium.ratings[side.value][p.id], g)

    def _trainingRates(self, registry: Registry, g: int, side: Side) -> None:
        """Each role's run of the generation: its last evaluation, and a random player's in its place."""
        for role in Role:
            response = registry.generations.response(g, side, role)
            if response is not None and response.run is not None:
                self.writer.add_scalar(f"train/{side.value}_{role.tag}_rate", response.lastRate, g)
                self.writer.add_scalar(f"train/{side.value}_{role.tag}_random_rate", response.randomRate, g)

    def _main(self, registry: Registry, g: int, side: Side, equilibrium: Equilibrium, table: MetaGame) -> None:
        """The side's latest main: its rating, its worst case, and its rate against each bot (the yardstick)."""
        w, main = self.writer, self._latest(registry, side, Role.main)
        w.add_scalar(f"main/{side.value}_rating", equilibrium.ratings[side.value][main.id], g)
        w.add_scalar(f"main/{side.value}_worst_case", table.worstCase(main), g)
        for opponent in table.opponents(main):
            if opponent.kind == PlayerKind.bot:  # the yardstick: comparable whatever the population holds
                w.add_scalar(f"yardstick/{side.value}_vs_{opponent.name}", table.winRate(main, opponent), g)

    def _exploiters(self, registry: Registry, g: int, side: Side) -> None:
        """How exploitable the main is (the main exploiter's probe and check, and
        how many runs it has taken), and how far the league exploiter beats the
        mix it trained against."""
        w = self.writer
        response = registry.generations.response(g, side, Role.exploiter)
        verdict = registry.generations.verdict(response.id) if response is not None else None
        if response is not None and verdict is not None and verdict.checkRate is not None:
            w.add_scalar(f"exploit/{side.value}_main_exploiter_check", verdict.checkRate, g)
            if verdict.mixRate is not None:
                w.add_scalar(f"exploit/{side.value}_mix_vs_main", verdict.mixRate, g)
            if verdict.probeRate is not None:
                w.add_scalar(f"exploit/{side.value}_main_exploiter_probe", verdict.probeRate, g)
            w.add_scalar(f"exploit/{side.value}_main_exploiter_exploited", float(bool(verdict.exploited)), g)
            runs = registry.generations.runsSinceReset(side, Role.exploiter, g)
            w.add_scalar(f"exploit/{side.value}_main_exploiter_runs", runs, g)
        league = registry.generations.response(g, side, Role.leagueExploiter)
        if league is not None and league.lastRate is not None:
            w.add_scalar(f"exploit/{side.value}_league_exploiter_vs_mix", league.lastRate, g)

    @staticmethod
    def _latest(registry: Registry, side: Side, role: Role):
        champion = registry.population.latestChampion(side, role)
        if champion is None:
            raise ValueError(f"no {side.value} {role.value} has joined yet")
        return champion


def _nashConv(gains: dict[Side, float], exploits: dict[Side, float | None]) -> float | None:
    """NashConv: every population's league exploiter's gain, every best
    response's (the mains' without league exploiters)."""
    found = [gain for gain in exploits.values() if gain is not None]
    if found and len(found) == len(exploits):
        return sum(found)
    return sum(gains.values()) if gains else None
