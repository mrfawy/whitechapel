from pathlib import Path

from torch.utils.tensorboard import SummaryWriter

from whitechapel.core.game import Game
from whitechapel.core.population import Population, populationsOf
from whitechapel.train.league.equilibrium import Equilibrium
from whitechapel.train.league.match_totals import MatchTotals
from whitechapel.train.league.meta_game import MetaGame
from whitechapel.train.league.mixes import inMix
from whitechapel.train.league.models import PlayerKind, Role
from whitechapel.train.league.progress import exploitability, strength
from whitechapel.train.league.progress_plots import progressFigures
from whitechapel.train.league.registry import Registry


class LeagueCurves:
    """The league's TensorBoard curves (training/logs/tb/league-<name>/) of a
    league of `game`, one point per generation. A context manager: the writer
    closes at the end."""

    def __init__(self, game: Game, folder: Path, *, plots: bool = True):
        self.game = game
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
        for players in populationsOf(self.game):
            self._population(registry, g, players, equilibrium)
            self._trainingRates(registry, g, players)
            self._main(registry, g, players, equilibrium, table)
            if players in gains:
                w.add_scalar(f"psro/{players.name}_main_gain", gains[players], g)
            if exploits[players] is not None:
                w.add_scalar(f"psro/{players.name}_exploitability", exploits[players], g)
            point = strength(self.game, registry, totals, self._latest(registry, players, Role.main))
            if point.games:  # the fixed pool: its opponents' pool
                w.add_scalar(f"strength/{players.name}_main", point.rate, g)
            self._exploiters(registry, g, players)
        nashConv = _nashConv(gains, exploits)
        if nashConv is not None:
            w.add_scalar("psro/nash_conv", nashConv, g)
        if self.plots:  # TensorBoard's images, a slider per generation
            for name, figure in progressFigures(self.game, registry).items():
                w.add_figure(f"progress/{name}", figure, g)
        w.flush()

    def _gains(
        self, registry: Registry, g: int, table: MetaGame
    ) -> tuple[dict[Population, float], dict[Population, float | None]]:
        """Each new main's gain on the mix it trained against (half its games; none
        without a start mix), and PSRO's exploitability: each league exploiter's,
        a pure best response's, gain on that mix."""
        startMix = registry.generations.startMix(g)
        every = populationsOf(self.game)
        gains = (
            {players: table.gain(self._latest(registry, players, Role.main), startMix) for players in every}
            if startMix
            else {}
        )
        row = next((gains for gen, gains in exploitability(self.game, registry) if gen == g), [None] * len(every))
        return gains, dict(zip(every, row, strict=True))

    def _population(self, registry: Registry, g: int, players: Population, equilibrium: Equilibrium) -> None:
        """The population's players and its support (players in the mix), and each bot's rating."""
        w, members = self.writer, registry.players.all(players)
        w.add_scalar(f"league/{players.name}_population", len(members), g)
        support = sum(1 for p in members if inMix(equilibrium.weights[players.name][p.id]))
        w.add_scalar(f"league/{players.name}_support", support, g)
        for p in members:
            if p.kind == PlayerKind.bot:
                w.add_scalar(f"bots/{players.name}_{p.name}_rating", equilibrium.ratings[players.name][p.id], g)

    def _trainingRates(self, registry: Registry, g: int, players: Population) -> None:
        """Each role's run of the generation, from its verdict: its end network's
        win rate against its opponents, and its start network's on the same games."""
        for role in Role:
            response = registry.generations.response(g, players, role)
            if response is not None and response.endRate is not None and response.startRate is not None:
                self.writer.add_scalar(f"train/{players.name}_{role.tag}_rate", response.endRate, g)
                self.writer.add_scalar(f"train/{players.name}_{role.tag}_start_rate", response.startRate, g)

    def _main(self, registry: Registry, g: int, players: Population, equilibrium: Equilibrium, table: MetaGame) -> None:
        """The population's latest main: its rating, its worst case, and its rate against each bot (the yardstick)."""
        w, main = self.writer, self._latest(registry, players, Role.main)
        w.add_scalar(f"main/{players.name}_rating", equilibrium.ratings[players.name][main.id], g)
        w.add_scalar(f"main/{players.name}_worst_case", table.worstCase(main), g)
        for opponent in table.opponents(main):
            if opponent.kind == PlayerKind.bot:  # the yardstick: comparable whatever the population holds
                w.add_scalar(f"yardstick/{players.name}_vs_{opponent.name}", table.winRate(main, opponent), g)

    def _exploiters(self, registry: Registry, g: int, players: Population) -> None:
        """How exploitable the main is (the main exploiter's probe and check, and
        how many runs it has taken), and how far the league exploiter beats the
        mix it trained against."""
        w = self.writer
        response = registry.generations.response(g, players, Role.exploiter)
        verdict = registry.generations.verdict(response.id) if response is not None else None
        if response is not None and verdict is not None and verdict.checkRate is not None:
            w.add_scalar(f"exploit/{players.name}_main_exploiter_check", verdict.checkRate, g)
            if verdict.mixRate is not None:
                w.add_scalar(f"exploit/{players.name}_mix_vs_main", verdict.mixRate, g)
            if verdict.probeRate is not None:
                w.add_scalar(f"exploit/{players.name}_main_exploiter_probe", verdict.probeRate, g)
            w.add_scalar(f"exploit/{players.name}_main_exploiter_exploited", float(bool(verdict.exploited)), g)
            runs = registry.generations.runsSinceReset(players, Role.exploiter, g)
            w.add_scalar(f"exploit/{players.name}_main_exploiter_runs", runs, g)
        league = registry.generations.response(g, players, Role.leagueExploiter)
        if league is not None and league.endRate is not None:
            w.add_scalar(f"exploit/{players.name}_league_exploiter_vs_mix", league.endRate, g)

    @staticmethod
    def _latest(registry: Registry, players: Population, role: Role):
        champion = registry.players.latestChampion(players, role)
        if champion is None:
            raise ValueError(f"no {players.name} {role.value} has joined yet")
        return champion


def _nashConv(gains: dict[Population, float], exploits: dict[Population, float | None]) -> float | None:
    """NashConv: every population's league exploiter's gain, its best response's (the
    mains' without league exploiters)."""
    found = [gain for gain in exploits.values() if gain is not None]
    if found and len(found) == len(exploits):
        return sum(found)
    return sum(gains.values()) if gains else None
