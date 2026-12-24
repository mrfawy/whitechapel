from dataclasses import dataclass

from whitechapel.agents.networks import NetworkSpec
from whitechapel.core.option import option
from whitechapel.core.reward_settings import RewardSettings
from whitechapel.train.auxiliary_config import AuxiliaryConfig
from whitechapel.train.imitate_config import ImitateConfig
from whitechapel.train.ppo_config import PPOConfig
from whitechapel.train.ppo_schedule import PPOSchedule


@dataclass(frozen=True)
class RunSide:
    """One side's table of a run config (`[jack]`, `[police]` for Whitechapel),
    with the same key paths as a league's side, every key without the side's
    name (the table names it): where its network starts (`start`; left out, a
    new network of its `[<side>.actor]` and `[<side>.critic]` shape), its rewards
    (`[<side>.rewards]`, the game's for the side), its PPO settings and schedule
    (`[<side>.ppo]`), what it imitates (`[<side>.imitate]`) and its auxiliary
    step (`[<side>.auxiliary]`). The run uses the table of the side it trains;
    the others are read and checked too, unused (train/run_side_options.py)."""

    start: str | None = option(
        default=None, helpText="the checkpoint {side}'s network starts from, its shape too (left out: a new network)"
    )
    rewards: RewardSettings | None = None
    network: NetworkSpec | None = None  # a new network's shape, when there is no start
    ppo: PPOConfig = PPOConfig()
    schedule: PPOSchedule = PPOSchedule()
    imitate: ImitateConfig = ImitateConfig()
    auxiliary: AuxiliaryConfig = AuxiliaryConfig()
