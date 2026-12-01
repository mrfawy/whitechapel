from pathlib import Path

from torch.utils.tensorboard import SummaryWriter

from rl.side import Side
from training.league.equilibrium import Equilibrium
from training.league.meta_game import MetaGame
from training.league.mixes import MIN_WEIGHT
from training.league.models import PlayerKind, Role
from training.league.registry import Registry


class LeagueCurves:
    """The league's TensorBoard curves (training/logs/tb/league-<name>/), one
    point per generation. A context manager: the writer closes at the end."""

    def __init__(self, folder: Path):
        self.writer = SummaryWriter(str(folder))

    def __enter__(self) -> "LeagueCurves":
        return self

    def __exit__(self, *exception) -> None:
        self.writer.close()

    def record(
        self, registry: Registry, generation: int, equilibrium: Equilibrium, table: MetaGame, exploiters: bool
    ) -> None:
        """The curves at the end of `generation`, from its equilibrium and table."""
        g, w = generation, self.writer
        # PSRO's exploitability estimate: how much each new main gains on the mix it trained against
        startMix = registry.startMix(g)
        gains = {}
        if startMix:
            gains = {side: table.gain(self._latest(registry, side, Role.main), startMix) for side in Side}
        w.add_scalar("league/value", equilibrium.value, g)
        for side in Side:
            members = registry.players(side)
            w.add_scalar(f"league/{side.value}_population", len(members), g)
            w.add_scalar(
                f"league/{side.value}_support",
                sum(1 for p in members if equilibrium.weights[side][p.id] > MIN_WEIGHT),
                g,
            )
            for p in members:
                if p.kind == PlayerKind.bot:
                    w.add_scalar(f"bots/{side.value}_{p.name}_rating", equilibrium.ratings[side][p.id], g)
            for role in Role if exploiters else [Role.main]:
                response = registry.response(g, side, role)
                if response is not None:
                    w.add_scalar(f"train/{side.value}_{role.value}_rate", response.lastRate, g)
                    w.add_scalar(f"train/{side.value}_{role.value}_random_rate", response.randomRate, g)
            main = self._latest(registry, side, Role.main)
            w.add_scalar(f"main/{side.value}_rating", equilibrium.ratings[side][main.id], g)
            w.add_scalar(f"main/{side.value}_worst_case", table.worstCase(main), g)
            for opponent in table.police if side == Side.jack else table.jacks:
                if opponent.kind == PlayerKind.bot:  # the yardstick: comparable whatever the population holds
                    w.add_scalar(f"yardstick/{side.value}_vs_{opponent.name}", table.winRate(main, opponent), g)
            if gains:
                w.add_scalar(f"psro/{side.value}_main_gain", gains[side], g)
            if exploiters:
                exploiter = self._latest(registry, side, Role.exploiter)
                target = self._latest(registry, side.opponent, Role.main)
                # how far a learner trained only against the other side's main beats it
                w.add_scalar(f"exploit/{side.value}_exploiter_vs_main", table.winRate(exploiter, target), g)
        if gains:
            w.add_scalar("psro/nash_conv", sum(gains.values()), g)  # NashConv: both sides' gains
        w.flush()

    @staticmethod
    def _latest(registry: Registry, side: Side, role: Role):
        champion = registry.latestChampion(side, role)
        if champion is None:
            raise ValueError(f"no {side.value} {role.value} has joined yet")
        return champion
