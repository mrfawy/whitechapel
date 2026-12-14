import random
from collections.abc import Callable, Iterator

import numpy as np

from whitechapel.agents import makePolicy
from whitechapel.core.game import Game
from whitechapel.core.policy import Policy
from whitechapel.core.side import Side
from whitechapel.core.turn_based_env import TurnBasedEnv
from whitechapel.train.imitation.imitation_stage import ImitationStage

Leaf = tuple[str, ...]  # a key path into a nested observation

FLOAT16_MAX = 65_504.0


class Demonstrations:
    """A teacher's recorded decisions (doc/rl-review.md R6.6): per decision, the
    observation its side saw (the action mask included; the privileged part
    too, for the critic), the action it took, and the discounted return that
    followed, from the same rewards the learner gets in training (the outcome
    and the shaping, credited to the decision before them).

    Observations are kept as float16, half the memory of float32: they hold
    flags, shares and small counts, which float16 holds exactly enough."""

    def __init__(self, leaves: dict[Leaf, np.ndarray], actions: np.ndarray, returns: np.ndarray):
        self.leaves, self.actions, self.returns = leaves, actions, returns

    def __len__(self) -> int:
        return len(self.actions)

    @classmethod
    def record(cls, game: Game, side: Side, stage: ImitationStage, seed: int, gamma: float) -> "Demonstrations":
        """Whole games of `game` between the stage's teacher and each of its
        opponents in turn (game g on seed `seed + g`), until `stage.decisions` of
        its decisions are recorded, each kept with probability `stage.keep`. The
        env runs what either side's observation reads (the critic's privileged
        part included) and what the players read."""
        player = makePolicy(game, side, stage.teacher)  # made once: a network teacher loads its checkpoint once
        others = [makePolicy(game, side.opponent, opponent) for opponent in stage.opponents]
        reads = frozenset().union(
            *(game.observationReads(s) for s in game.sides), *(p.reads for p in [player, *others])
        )
        env = game.env(game.episodes[-1], reads)
        keeper = random.Random(seed)
        rows: dict[Leaf, list[np.ndarray]] = {}
        actions: list[int] = []
        returns: list[float] = []
        played = 0
        while len(actions) < stage.decisions:
            players = {side: player, side.opponent: others[played % len(others)]}
            taken, rewards = _playGame(env, players, side, seed + played, lambda: keeper.random() < stage.keep)
            for (observation, action), value in zip(taken, discountedReturns(rewards, gamma), strict=True):
                if observation is None:
                    continue
                for leaf, array in _leaves(observation):
                    rows.setdefault(leaf, []).append(array)
                actions.append(action)
                returns.append(value)
            played += 1
        decisions = stage.decisions
        leaves = {leaf: _float16(leaf, np.stack(arrays[:decisions])) for leaf, arrays in rows.items()}
        return cls(leaves, np.asarray(actions[:decisions]), np.asarray(returns[:decisions], dtype=np.float32))

    def split(self, share: float, seed: int) -> tuple["Demonstrations", "Demonstrations"]:
        """Shuffled into two parts, the second holding `share` of the decisions."""
        order = np.random.default_rng(seed).permutation(len(self))
        cut = len(self) - int(len(self) * share)
        return self._take(order[:cut]), self._take(order[cut:])

    def batches(
        self, size: int, rng: np.random.Generator | None = None
    ) -> Iterator[tuple[dict, np.ndarray, np.ndarray]]:
        """(observations, actions, returns) in batches of `size`, shuffled by `rng` (in order without one)."""
        order = rng.permutation(len(self)) if rng is not None else np.arange(len(self))
        for start in range(0, len(self), size):
            part = order[start : start + size]
            yield self.observations(part), self.actions[part], self.returns[part]

    def observations(self, rows: np.ndarray) -> dict:
        """The nested observations of these rows, as float32 arrays (a batch)."""
        nested: dict = {}
        for leaf, array in self.leaves.items():
            node = nested
            for key in leaf[:-1]:
                node = node.setdefault(key, {})
            node[leaf[-1]] = array[rows].astype(np.float32)
        return nested

    def _take(self, rows: np.ndarray) -> "Demonstrations":
        return Demonstrations({k: v[rows] for k, v in self.leaves.items()}, self.actions[rows], self.returns[rows])


def discountedReturns(rewards: list[float], gamma: float) -> list[float]:
    """Each decision's return: its reward plus the discounted returns after it."""
    returns, following = [], 0.0
    for reward in reversed(rewards):
        following = reward + gamma * following
        returns.append(following)
    return returns[::-1]


def _leaves(observation: dict, path: Leaf = ()) -> Iterator[tuple[Leaf, np.ndarray]]:
    for key, value in observation.items():
        if isinstance(value, dict):
            yield from _leaves(value, (*path, key))
        else:
            yield (*path, key), np.asarray(value)


def _float16(leaf: Leaf, array: np.ndarray) -> np.ndarray:
    if np.abs(array).max(initial=0.0) > FLOAT16_MAX:
        raise ValueError(f"observation {'/'.join(leaf)} holds values too large for float16")
    return array.astype(np.float16)


def _playGame(
    env: TurnBasedEnv, players: dict[Side, Policy], side: Side, seed: int, keeps: Callable[[], bool]
) -> tuple[list[tuple[dict | None, int]], list[float]]:
    """One whole game on `seed`: each of `side`'s decisions, its observation if
    `keeps()` says to record it (None if not), and the reward that followed
    each decision (credited to the decision before it)."""
    env.reset(seed=seed)
    rng = random.Random(seed)
    for s in env.possible_agents:  # the first side's episode starts first, as in every played game
        players[s].startEpisode(rng)
    taken: list[tuple[dict | None, int]] = []
    rewards: list[float] = []
    while not all(env.terminations.values()):
        mover = env.agent_selection
        observation = env.observe(mover) if mover == side and keeps() else None
        if observation is not None and not isinstance(observation, dict):
            raise TypeError(f"the observations are dicts, not {type(observation).__name__}")
        action = players[mover].act(env, rng)
        if mover == side:
            taken.append((observation, action))
            rewards.append(0.0)
        env.step(action)
        if rewards:
            rewards[-1] += env.rewards[side]
    return taken, rewards
