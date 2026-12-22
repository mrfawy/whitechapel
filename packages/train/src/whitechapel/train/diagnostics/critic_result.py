from dataclasses import dataclass

from whitechapel.train.diagnostics.return_target import ReturnTarget


@dataclass(frozen=True)
class CriticResult:
    """What the critic probe found (critic_probe.py): for each return target,
    the best share of the held-out games' returns a fresh critic of the
    network's shape explains, over its epochs (`fresh`), and the share the
    network's own critic explains (`own`); a share is 1 - Var(return - value) /
    Var(return), None where the returns don't vary or the critic can't be read."""

    population: str
    games: int
    heldOutGames: int
    trainingDecisions: int
    heldOutDecisions: int
    epochs: int
    fresh: dict[ReturnTarget, float | None]
    own: dict[ReturnTarget, float | None]

    def report(self) -> str:
        lines = [
            f"{self.population}: can a position predict how the game goes? {self.games} games, the last "
            f"{self.heldOutGames} in which it decided held out ({self.trainingDecisions} decisions to train on, "
            f"{self.heldOutDecisions} held out); a fresh critic of the network's shape trains {self.epochs} epochs "
            "per target",
            "the share of the held-out returns explained, 1 - Var(return - value) / Var(return) "
            "(fresh: its best epoch; own: the network's critic):",
        ]
        width = max(len(target.value) for target in ReturnTarget)
        for target in ReturnTarget:
            lines.append(
                f"  {target.value:{width}s}  fresh {_share(self.fresh[target]):>5s}  own {_share(self.own[target]):>5s}"
                f"  ({target.meaning})"
            )
        return "\n".join(lines)


def _share(share: float | None) -> str:
    return f"{share:.0%}" if share is not None else "-"
