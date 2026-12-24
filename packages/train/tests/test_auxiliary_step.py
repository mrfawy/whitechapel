"""The auxiliary heads' training step (train/auxiliary_step.py, doc/auxiliary-heads.md)
and the PPO that runs it (train/ppo.py), on the toy game: the chaser may learn
where home is."""

import numpy as np
import pytest
import torch
from tianshou.algorithm.modelfree.ppo import PPO
from tianshou.data import Collector, SequenceSummaryStats, VectorReplayBuffer
from tianshou.data.types import RolloutBatchProtocol
from tianshou.env import DummyVectorEnv
from torch.distributions import Categorical, kl_divergence

from whitechapel.agents.networks import AuxiliaryLearner, NetworkSpec
from whitechapel.toy.toy import GAME
from whitechapel.toy.toy_side import ToySide
from whitechapel.train.auxiliary_config import AuxiliaryConfig
from whitechapel.train.auxiliary_step import AuxiliaryStep
from whitechapel.train.auxiliary_training_stats import AuxiliaryTrainingStats
from whitechapel.train.env_settings import EnvSettings
from whitechapel.train.envs import envFactory
from whitechapel.train.policy_mix import PolicyMix
from whitechapel.train.ppo import ppo
from whitechapel.train.ppo_with_auxiliary import PPOWithAuxiliary
from whitechapel.train.single_agent_env import SingleAgentEnv
from whitechapel.train.train_config import TrainConfig
from whitechapel.train.weighted_opponent import WeightedOpponent

HIDDEN = 16
MAX_GRAD_NORM = 0.5  # PPO's default


def chaserEnv() -> SingleAgentEnv:
    greedy = PolicyMix.of(GAME, ToySide.runner, [WeightedOpponent("greedy")])
    return envFactory(GAME, ToySide.chaser, greedy, EnvSettings("full"))()


def networks(env: SingleAgentEnv, *, auxiliary: bool):
    """A new chaser actor and critic, with auxiliary heads or without."""
    network = NetworkSpec.of("gnn", hidden=HIDDEN, layers=1, auxiliary=auxiliary)
    return network.build(env.observation_space, int(env.action_space.n), GAME.graph(ToySide.chaser))


def headed(env: SingleAgentEnv) -> AuxiliaryLearner:
    """A new chaser actor with auxiliary heads (home)."""
    actor, _ = networks(env, auxiliary=True)
    if not isinstance(actor, AuxiliaryLearner):
        raise TypeError(f"a chaser with heads is an AuxiliaryLearner, not a {type(actor).__name__}")
    return actor


def decisions(env: SingleAgentEnv, count: int, seed: int = 0) -> RolloutBatchProtocol:
    """`count` of a new chaser's decisions, as PPO's update gets them from the buffer."""
    torch.manual_seed(seed)
    collecting = ppo(*networks(env, auxiliary=False), env, TrainConfig(side=ToySide.chaser), 0.99)
    collector = Collector(collecting, DummyVectorEnv([chaserEnv]), VectorReplayBuffer(count, 1))
    collector.reset(reset_buffer=True)
    collector.collect(n_step=count)
    batch, _ = collector.buffer.sample(0)
    return batch


def moved(actor: AuxiliaryLearner, batch: RolloutBatchProtocol, before: torch.Tensor) -> float:
    """How far the policy moved on the batch: KL(before || now), the mean over its decisions."""
    with torch.no_grad():
        now = actor(batch.obs)[0]
    return kl_divergence(Categorical(logits=before), Categorical(logits=now)).mean().item()


def test_an_actor_without_heads_trains_with_tianshous_ppo_and_one_with_heads_adds_the_step():
    env = chaserEnv()
    config = TrainConfig(side=ToySide.chaser)
    plain = ppo(*networks(env, auxiliary=False), env, config, 0.99)
    assert type(plain) is PPO  # exactly as without heads: PPO's own class, settings and updates
    assert isinstance(ppo(*networks(env, auxiliary=True), env, config, 0.99), PPOWithAuxiliary)


def test_the_step_teaches_the_heads_and_logs_each_targets_parts():
    torch.manual_seed(0)
    np.random.seed(0)
    env = chaserEnv()
    actor = headed(env)
    batch = decisions(env, 512)
    step = AuxiliaryStep(actor, AuxiliaryConfig(learningRate=3e-3), MAX_GRAD_NORM)
    first = step.run(batch, 64)
    for _ in range(8):
        last = step.run(batch, 64)
    assert set(first) == {"home/loss", "home/one_of_n", "kl"}
    assert last["home/loss"] < first["home/loss"] - 0.3  # the chaser learns where home may be
    assert last["home/one_of_n"] == pytest.approx(np.exp(last["home/loss"]), rel=0.2)


def test_the_guard_keeps_the_policy_where_ppo_left_it():
    env = chaserEnv()
    batch = decisions(env, 512)

    def movedBy(cloneWeight: float) -> float:
        torch.manual_seed(0)
        np.random.seed(0)
        actor = headed(env)
        with torch.no_grad():
            before = actor(batch.obs)[0]
        AuxiliaryStep(actor, AuxiliaryConfig(learningRate=3e-3, cloneWeight=cloneWeight), MAX_GRAD_NORM).run(batch, 64)
        return moved(actor, batch, before)

    guarded, unguarded = movedBy(1.0), movedBy(0.0)
    assert guarded < 0.01 and guarded < unguarded


def test_an_updates_stats_carry_the_steps_measures_next_to_ppos_losses():
    ppoLoss = SequenceSummaryStats.from_sequence([1.0])
    stats = AuxiliaryTrainingStats(
        loss=ppoLoss,
        actor_loss=ppoLoss,
        vf_loss=ppoLoss,
        ent_loss=ppoLoss,
        gradient_steps=4,
        auxiliary={"home/loss": 1.5, "kl": 0.001},
    )
    losses = stats.get_loss_stats_dict()
    assert losses["auxiliary/home/loss"] == 1.5 and losses["auxiliary/kl"] == 0.001 and losses["loss"] == 1.0
    assert all(isinstance(value, float | int) for value in losses.values())  # Tianshou averages each


def test_the_steps_settings_are_never_negative():
    with pytest.raises(ValueError, match="0 or more"):
        AuxiliaryConfig(passes=-1)
