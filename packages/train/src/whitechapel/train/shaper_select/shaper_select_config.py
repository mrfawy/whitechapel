from dataclasses import dataclass, replace

from whitechapel.core.option import option
from whitechapel.core.reward_settings import RewardSettings
from whitechapel.train.objective import Objective
from whitechapel.train.train_config import TrainConfig

FEWEST_SHAPERS = 2  # the baseline and one to measure against it


@dataclass(frozen=True)
class ShaperSelectConfig:
    """One shaper selection (train/shaper_select/): a run config (`run`, every
    candidate's run but for its side's shaper and its label) and the selector's
    own keys: its `name` (its folder, and the start of its runs' labels), the
    trained side's `shapers` to try, by name, the `baseline` among them that
    the others are measured against, and `parallel`, the runs at a time.
    `rewards` holds each candidate's rewards, by shaper: the game's for the
    run's side, with the run config's reward keys and the shaper
    (`Game.rewardsFor`, which refuses a shaper the side has none of)."""

    run: TrainConfig
    rewards: dict[str, RewardSettings]
    name: str = option(
        default="", helpText="its folder, training/shaper_selections/<name>/, and the start of its runs' labels"
    )
    shapers: tuple[str, ...] = option(default=(), helpText="the trained side's shapers to try, by name")
    baseline: str = option(default="none", helpText="the shaper the others are measured against: one of them")
    parallel: int = option(default=1, helpText="runs at a time, each with the run config's envs")

    def __post_init__(self):
        self._checkShapers()
        self._checkRun()

    def _checkShapers(self) -> None:
        """A name, the baseline and another shaper, each once, each with its rewards."""
        if not self.name:
            raise ValueError("a shaper selection needs a name: its folder under training/shaper_selections/")
        if len(set(self.shapers)) != len(self.shapers) or len(self.shapers) < FEWEST_SHAPERS:
            raise ValueError(f"a shaper selection tries {FEWEST_SHAPERS} shapers or more, each once: {self.shapers}")
        if self.baseline not in self.shapers:
            raise ValueError(f"the baseline, {self.baseline!r}, is one of the shapers: {', '.join(self.shapers)}")
        if set(self.rewards) != set(self.shapers):
            raise ValueError(f"each shaper has its rewards: {sorted(self.rewards)} for {', '.join(self.shapers)}")

    def _checkRun(self) -> None:
        """PPO runs (shaping is what PPO learns from), labelled by the selection, at least one at a time."""
        if self.run.objective != Objective.ppo:
            raise ValueError(f"a shaper selection compares ppo runs, not {self.run.objective.value} runs")
        if self.run.runLabel:
            raise ValueError("a shaper selection labels its runs by its name and their shaper: give no run-label")
        if self.parallel < 1:
            raise ValueError(f"a shaper selection runs at least 1 run at a time, not {self.parallel}")

    def runOf(self, shaper: str) -> TrainConfig:
        """The candidate's run: the selection's, with the shaper's rewards and a label of its own."""
        return replace(self.run, rewards=self.rewards[shaper], runLabel=f"{self.name}-{shaper}")
