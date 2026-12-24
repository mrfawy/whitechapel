"""Toy games played for the telemetry tests, with or without a recorder."""

import random
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from pettingzoo import AECEnv

from whitechapel.core.policy import Policy
from whitechapel.core.policy_registry import POLICIES
from whitechapel.core.testing.bounded import steps
from whitechapel.core.turn_based_env import TurnBasedEnv
from whitechapel.telemetry.recorder import Recorder
from whitechapel.toy.toy import GAME
from whitechapel.toy.toy_rewards import HOME, PURSUIT, ToyRewards
from whitechapel.toy.toy_side import ToySide

PLAYERS = {"runner": "random", "chaser": "greedy"}  # the players' specs, as a trace names them
SHAPED = ToyRewards(runnerShaper=HOME, chaserShaper=PURSUIT)  # rewards with shaping, so that positions pay
MOST_STEPS = 100  # a toy game is much shorter
READS = GAME.observationReads(
    ToySide.chaser
)  # what both sides' observations read: the runner's trail, as a replay runs


@dataclass
class Played:
    """What a game showed at each decision, before its move (the side to move,
    its observation, the legal moves, the rewards of the step before), the
    moves (side, action), and the rewards of its last step."""

    positions: list[tuple[Any, ...]] = field(default_factory=list)
    moves: list[tuple[str, int]] = field(default_factory=list)
    lastRewards: dict[str, float] = field(default_factory=dict)


def bots() -> dict[ToySide, Policy]:
    return {
        ToySide.runner: POLICIES.make(ToySide.runner, "random"),
        ToySide.chaser: POLICIES.make(ToySide.chaser, "greedy"),
    }


def recorder() -> Recorder:
    """A recorder around a new toy env of the whole game, with shaping."""
    return Recorder(plainEnv(), GAME, "full", lambda: PLAYERS)


def plainEnv() -> TurnBasedEnv:
    """A new toy env of the whole game, with shaping, running what both sides' observations read."""
    return GAME.env("full", READS, SHAPED)


def position(env: Any) -> tuple[Any, ...]:
    """What the env shows before a move, in values a test compares."""
    side = env.agent_selection
    return (side.value, digest(env.observe(side)), tuple(env.legalActions()), rewards(env))


def rewards(env: Any) -> dict[str, float]:
    return {side.value: reward for side, reward in env.rewards.items()}


def digest(observation: dict) -> tuple:
    """An observation (nested dicts of arrays) as nested tuples of its keys and values."""
    return tuple(
        (key, digest(value) if isinstance(value, dict) else np.asarray(value).tobytes())
        for key, value in sorted(observation.items())
    )


def play(env: AECEnv, rng: random.Random, seed: int | None = None) -> Played:
    """One game with the bots, from a reset with `seed` (None: the env draws one)."""
    env.reset(seed=seed)
    players = bots()
    for player in players.values():
        player.startEpisode(rng)
    played = Played()
    for _ in steps(MOST_STEPS):
        if all(env.terminations.values()):
            break
        played.positions.append(position(env.unwrapped))
        side = env.agent_selection
        action = players[side].act(env.unwrapped, rng)
        played.moves.append((side.value, action))
        env.step(action)
    played.lastRewards = rewards(env.unwrapped)
    return played
