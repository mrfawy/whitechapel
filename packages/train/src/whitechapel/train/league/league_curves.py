from pathlib import Path

from torch.utils.tensorboard import SummaryWriter

from whitechapel.core.game import Game
from whitechapel.core.side import Side
from whitechapel.train.league.equilibrium import Equilibrium
from whitechapel.train.league.match_totals import MatchTotals
from whitechapel.train.league.meta_game import MetaGame
from whitechapel.train.league.mixes import MIN_WEIGHT
from whitechapel.train.league.models import PlayerKind, Role
from whitechapel.train.league.progress import exploitability, strength
from whitechapel.train.league.progress_plots import progressFigures
from whitechapel.train.league.registry import Registry


class LeagueCurves:
    """The league's TensorBoard curves (training/logs/tb/league-<name>/) of a
    league of `game`, one point per generation. A context manager: the writer
    closes at the end."""

    def __init__(self, game: Game, folder: Path, plots: bool = True):
        self.game = game
        self.writer = SummaryWriter(str(folder))
        self.plots = plots  # the progress plots as images, besides the scalars

    def __enter__(self) -> "LeagueCurves":
        return self

    def __exit__(self, *exception) -> None:
        self.writer.close()

    def record(self, registry: Registry, generation: int, equilibrium: Equilibrium, table: MetaGame) -> None:
        """The curves at the end of `generation`, from its equilibrium and table."""
        g, w, sides = generation, self.writer, self.game.sides
        mains = {side: registry.latestChampion(side, Role.main) for side in sides}
        # how much each new main gains on the mix it trained against (half its games); a skipped side has no new main
        startMix = registry.startMix(g)
        gains = {}
        if startMix:
            gains = {
                side: table.gain(main, startMix)
                for side, main in mains.items()
                if main is not None and main.generation == g
            }
        # PSRO's exploitability: how much each league exploiter, a pure best response, gains on that mix
        exploits = dict(
            zip(
                sides,
                next((r[1:] for r in exploitability(self.game, registry) if r[0] == g), (None, None)),
                strict=True,
            )
        )
        totals = MatchTotals(registry.matches())
        w.add_scalar("league/value", equilibrium.value, g)
        for side in sides:
            members = registry.players(side)
            w.add_scalar(f"league/{side.value}_population", len(members), g)
            w.add_scalar(
                f"league/{side.value}_support",
                sum(1 for p in members if equilibrium.weights[side.value][p.id] > MIN_WEIGHT),
                g,
            )
            for p in members:
                if p.kind == PlayerKind.bot:
                    w.add_scalar(f"bots/{side.value}_{p.name}_rating", equilibrium.ratings[side.value][p.id], g)
            for role in Role:
                response = registry.response(g, side, role)
                if response is not None and response.run is not None:
                    w.add_scalar(f"train/{side.value}_{role.tag}_rate", response.lastRate, g)
                    w.add_scalar(f"train/{side.value}_{role.tag}_random_rate", response.randomRate, g)
            main = mains[side]
            if main is not None:  # a skipped side may never have had one
                w.add_scalar(f"main/{side.value}_rating", equilibrium.ratings[side.value][main.id], g)
                w.add_scalar(f"main/{side.value}_worst_case", table.worstCase(main), g)
                for opponent in table.opponents(main):
                    if opponent.kind == PlayerKind.bot:  # the yardstick: comparable whatever the population holds
                        w.add_scalar(f"yardstick/{side.value}_vs_{opponent.name}", table.winRate(main, opponent), g)
                point = strength(self.game, registry, totals, main)
                if point.games:  # the fixed pool: the other side's bots and imports
                    w.add_scalar(f"strength/{side.value}_main", point.rate, g)
            if side in gains:
                w.add_scalar(f"psro/{side.value}_main_gain", gains[side], g)
            if exploits[side] is not None:
                w.add_scalar(f"psro/{side.value}_exploitability", exploits[side], g)
            self._exploiters(registry, g, side)
        found = [gain for gain in exploits.values() if gain is not None]
        if len(found) == 2:  # NashConv: both best responses' gains (the mains' without league exploiters)
            w.add_scalar("psro/nash_conv", sum(found), g)
        elif len(gains) == 2:
            w.add_scalar("psro/nash_conv", sum(gains.values()), g)
        if self.plots:
            for name, figure in progressFigures(
                self.game, registry
            ).items():  # TensorBoard's images, a slider per generation
                w.add_figure(f"progress/{name}", figure, g)
        w.flush()

    def _exploiters(self, registry: Registry, g: int, side: Side) -> None:
        """How exploitable the main is (the main exploiter's probe and check, and
        how many runs it has taken), and how far the league exploiter beats the
        mix it trained against."""
        w = self.writer
        response = registry.response(g, side, Role.exploiter)
        verdict = registry.verdict(response.id) if response is not None else None
        if response is not None and verdict is not None and verdict.checkRate is not None:
            w.add_scalar(f"exploit/{side.value}_main_exploiter_check", verdict.checkRate, g)
            if verdict.mixRate is not None:
                w.add_scalar(f"exploit/{side.value}_mix_vs_main", verdict.mixRate, g)
            if verdict.probeRate is not None:
                w.add_scalar(f"exploit/{side.value}_main_exploiter_probe", verdict.probeRate, g)
            w.add_scalar(f"exploit/{side.value}_main_exploiter_exploited", float(bool(verdict.exploited)), g)
            runs = registry.runsSinceReset(side, Role.exploiter, g)
            w.add_scalar(f"exploit/{side.value}_main_exploiter_runs", runs, g)
        league = registry.response(g, side, Role.leagueExploiter)
        if league is not None and league.lastRate is not None:
            w.add_scalar(f"exploit/{side.value}_league_exploiter_vs_mix", league.lastRate, g)
