from dataclasses import dataclass


@dataclass(frozen=True)
class RunVerdict:
    """A league run's verdict as its diagnosis shows it (train/league/run_judge.py):
    its start and end networks' win rates against its opponents on the same
    games, the noise of their difference (two standard errors), the result
    (better, level or worse) and the games each played."""

    start: float
    end: float
    noise: float
    result: str
    games: int

    def line(self) -> str:
        return f"{self.start:.0%} -> {self.end:.0%} (± {self.noise:.0%}, {self.result})"
