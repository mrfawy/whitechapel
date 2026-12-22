import functools
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from whitechapel.core.game import Game
from whitechapel.train.imitation.game_recorder import recordGame
from whitechapel.train.imitation.recorded_game import Leaf, RecordedGame
from whitechapel.train.imitation.recording_plan import RecordingPlan
from whitechapel.train.workers import inWorkers, oneThread

LEAF_PREFIX = "leaf:"  # a saved observation part's key: this, then its path into the observation
LEAF_JOIN = "/"


class Demonstrations:
    """Recorded decisions labelled by a teacher (doc/imitation-learning.md): per
    decision, the observation the side saw (the action mask included; the
    privileged part too, for the critic), the teacher's label, the discounted
    return that followed in the game played, from the same rewards the learner
    gets in training, and whether that game was the student's own (`ownGames`:
    DAgger's later rounds) or the teacher's. Observations are kept as float16
    (RecordedGame)."""

    def __init__(self, leaves: dict[Leaf, np.ndarray], actions: np.ndarray, returns: np.ndarray, ownGames: np.ndarray):
        self.leaves, self.actions, self.returns, self.ownGames = leaves, actions, returns, ownGames

    def __len__(self) -> int:
        return len(self.actions)

    @classmethod
    def record(cls, game: Game, plan: RecordingPlan, decisions: int, workers: int = 1) -> "Demonstrations":
        """The plan's games, `workers` at a time in worker processes, until
        `decisions` of the side's decisions are kept: the first games in their
        order, so the recording is the same however many workers play it."""
        games = [g for g in _recordGames(game, plan, decisions, workers) if g.labels]
        leaves = {leaf: np.concatenate([g.leaves[leaf] for g in games])[:decisions] for leaf in games[0].leaves}
        actions = np.asarray([a for g in games for a in g.labels][:decisions])
        returns = np.asarray([v for g in games for v in g.returns][:decisions], dtype=np.float32)
        return cls(leaves, actions, returns, np.full(len(actions), not plan.teacherPlays))

    def __add__(self, other: "Demonstrations") -> "Demonstrations":
        """Both recordings in one (DAgger's aggregate)."""
        if set(self.leaves) != set(other.leaves):
            raise ValueError("recordings of different observations can't be joined")
        leaves = {leaf: np.concatenate([array, other.leaves[leaf]]) for leaf, array in self.leaves.items()}
        return Demonstrations(
            leaves,
            np.concatenate([self.actions, other.actions]),
            np.concatenate([self.returns, other.returns]),
            np.concatenate([self.ownGames, other.ownGames]),
        )

    @property
    def judged(self) -> np.ndarray:
        """The decisions the critic learns from: those of the student's own
        games once there are any (their returns are its own values); otherwise
        every decision (the teacher's returns, the best there is)."""
        return self.ownGames if self.ownGames.any() else np.ones(len(self), dtype=bool)

    def split(self, share: float, seed: int) -> tuple["Demonstrations", "Demonstrations"]:
        """Shuffled into two parts, the second holding `share` of the decisions."""
        order = np.random.default_rng(seed).permutation(len(self))
        cut = len(self) - int(len(self) * share)
        return self._take(order[:cut]), self._take(order[cut:])

    def batches(
        self, size: int, rng: np.random.Generator | None = None
    ) -> Iterator[tuple[dict, np.ndarray, np.ndarray, np.ndarray]]:
        """(observations, labels, returns, judged) in batches of `size`, shuffled
        by `rng` (in order without one); `judged` marks the rows the critic learns from."""
        order = rng.permutation(len(self)) if rng is not None else np.arange(len(self))
        judged = self.judged
        for start in range(0, len(self), size):
            part = order[start : start + size]
            yield self.observations(part), self.actions[part], self.returns[part], judged[part]

    def observations(self, rows: np.ndarray) -> dict:
        """The nested observations of these rows, as float32 arrays (a batch)."""
        nested: dict = {}
        for leaf, array in self.leaves.items():
            node = nested
            for key in leaf[:-1]:
                node = node.setdefault(key, {})
            node[leaf[-1]] = array[rows].astype(np.float32)
        return nested

    def save(self, path: Path) -> None:
        """The recording in one file (compressed numpy arrays), so a warm-up's
        next round can go on from it in another process."""
        path.parent.mkdir(parents=True, exist_ok=True)
        leaves = {f"{LEAF_PREFIX}{LEAF_JOIN.join(leaf)}": array for leaf, array in self.leaves.items()}
        np.savez_compressed(path, actions=self.actions, returns=self.returns, ownGames=self.ownGames, **leaves)

    @classmethod
    def load(cls, path: Path) -> "Demonstrations":
        """A recording `save` wrote."""
        with np.load(path) as saved:
            leaves = {
                tuple(key.removeprefix(LEAF_PREFIX).split(LEAF_JOIN)): saved[key]
                for key in saved.files
                if key.startswith(LEAF_PREFIX)
            }
            return cls(leaves, saved["actions"], saved["returns"], saved["ownGames"])

    def _take(self, rows: np.ndarray) -> "Demonstrations":
        leaves = {k: v[rows] for k, v in self.leaves.items()}
        return Demonstrations(leaves, self.actions[rows], self.returns[rows], self.ownGames[rows])


def _recordGames(game: Game, plan: RecordingPlan, decisions: int, workers: int) -> list[RecordedGame]:
    """The plan's games 0, 1, 2, ... until they keep `decisions`: played in
    batches, each as large as the games kept so far say is still needed."""
    games: list[RecordedGame] = []
    kept = 0
    while kept < decisions:
        perGame = kept / len(games) if games else 0.0
        needed = int(np.ceil((decisions - kept) / perGame)) if perGame > 0 else workers
        indices = list(range(len(games), len(games) + max(workers, needed)))
        played = dict(inWorkers(functools.partial(recordGame, game, plan), indices, workers, oneThread))
        for index in indices:
            games.append(played[index])
            kept += len(played[index].labels)
    return games
