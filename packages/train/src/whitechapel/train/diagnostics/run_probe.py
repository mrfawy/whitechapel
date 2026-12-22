import math
import random
from collections import Counter

import numpy as np
import torch

from whitechapel.agents import makePolicy
from whitechapel.agents.checkpoint import Checkpoint
from whitechapel.agents.networks.tensors import batch
from whitechapel.agents.trained_policy import TrainedPolicy
from whitechapel.core.game import Game
from whitechapel.core.observation_keys import ACTION_MASK, EPISODE_END
from whitechapel.core.policy import Policy
from whitechapel.core.side import Side
from whitechapel.core.turn_based_env import TurnBasedEnv
from whitechapel.train.diagnostics.policy_probe import PolicyProbe
from whitechapel.train.diagnostics.probe_job import ProbeJob
from whitechapel.train.imitation.game_recorder import discountedReturns

TINY = 1e-12  # a probability floor, so a move one network never plays doesn't make the divergence infinite


class RunProbe:
    """Plays a ProbeJob's games and gathers its PolicyProbe: the end network
    plays the job's population's seats in turn (sampling, as in training)
    against an opponent drawn per game, on seeds `seed`, `seed + 1`, ...; at
    each of its decisions the start network is asked too, and the end network's
    critic judges the position."""

    def __init__(self, game: Game, job: ProbeJob):
        self.game, self.job = game, job
        seats = job.population.seats
        self.ends = {seat: _trained(game, seat, job.end) for seat in seats}
        self.starts = {seat: _trained(game, seat, job.start) for seat in seats}
        self.critic = _critic(game, job.end)
        self.gamma = game.defaultRewards().gamma(seats[0])
        self.positions: list[tuple[float, float, float]] = []  # per decision: changed, KL from the start, entropy
        self.values: list[float] = []  # per decision: the critic's value
        self.returns: list[float] = []  # per decision: the return that followed
        self.kinds: Counter = Counter()
        self.outcomes: list[float] = []  # per game: the outcome reward
        self.totals: list[float] = []  # per game: every reward
        self.wins = 0.0  # a draw counts half

    def run(self) -> PolicyProbe:
        draw = random.Random(self.job.seed)
        seats = self.job.population.seats
        for g in range(self.job.games):
            seat = seats[g % len(seats)]
            spec = draw.choices(self.job.opponents, self.job.weights)[0]
            self._play(seat, makePolicy(self.game, seat.opponent, spec), self.job.seed + g)
        changed, kl, entropy = (
            float(np.mean([p[i] for p in self.positions])) if self.positions else 0.0 for i in range(3)
        )
        games = self.job.games
        return PolicyProbe(
            games=games,
            decisions=len(self.positions),
            changed=changed,
            klFromStart=kl,
            entropy=entropy,
            kinds={kind: count / games for kind, count in sorted(self.kinds.items())},
            outcome=float(np.mean(self.outcomes)),
            shaping=float(np.mean(self.totals) - np.mean(self.outcomes)),
            criticExplained=_explained(self.values, self.returns) if self.critic is not None else None,
            winRate=self.wins / games,
        )

    def _play(self, side: Side, opponent: Policy, seed: int) -> None:
        env = self._env(opponent)
        env.reset(seed=seed)
        rng = random.Random(seed)
        players = {side: self.ends[side], side.opponent: opponent}
        for s in env.possible_agents:  # the first side's episode starts first, as in every played game
            players[s].startEpisode(rng)
        rewards: list[float] = []
        while not all(env.terminations.values()):
            mover = env.agent_selection
            if mover == side:
                self._look(env, side)
                rewards.append(0.0)
            action = players[mover].act(env, rng)
            if mover == side:
                self.kinds[self.game.actionKind(env, side, action)] += 1
            env.step(action)
            if rewards:
                rewards[-1] += env.rewards[side]
        self.returns += discountedReturns(rewards, self.gamma)
        self.outcomes.append(env.infos[side].get("outcome_reward", 0.0))
        self.totals.append(sum(rewards))
        winner = env.infos[side][EPISODE_END].winner
        self.wins += 0.5 if winner is None else float(winner == side)

    def _look(self, env: TurnBasedEnv, side: Side) -> None:
        """One of its positions: the two networks compared, and the critic's value."""
        observation = env.observe(side)
        self.positions.append(_compare(self.ends[side], self.starts[side], env, observation[ACTION_MASK]))
        if self.critic is not None:
            with torch.no_grad():
                self.values.append(float(self.critic(batch(observation)).squeeze()))

    def _env(self, opponent: Policy) -> TurnBasedEnv:
        """An env running what both seats' observations read (the critic's privileged part
        included) and what the players read."""
        game = self.game
        mine = frozenset().union(*(end.reads for end in self.ends.values()))
        reads = frozenset().union(*(game.observationReads(s) for s in game.sides), mine, opponent.reads)
        return game.env(game.episodes[-1], reads)


def probe(game: Game, job: ProbeJob) -> PolicyProbe:
    """The job's probe (a worker's job)."""
    return RunProbe(game, job).run()


def _trained(game: Game, seat: Side, spec: str) -> TrainedPolicy:
    policy = makePolicy(game, seat, spec)
    if not isinstance(policy, TrainedPolicy):
        raise ValueError(f"a run's networks are checkpoints, not {spec}")
    return policy


def _compare(
    end: TrainedPolicy, start: TrainedPolicy, env: TurnBasedEnv, mask: np.ndarray
) -> tuple[float, float, float]:
    """At one position: whether the likeliest legal move changed, the KL of the
    end network's legal-move probabilities from the start's, and their entropy."""
    legal = np.flatnonzero(mask)
    p = np.maximum(end.probabilities(env)[legal], TINY)
    q = np.maximum(start.probabilities(env)[legal], TINY)
    p, q = p / p.sum(), q / q.sum()
    changed = float(np.argmax(p) != np.argmax(q))
    return changed, float(np.sum(p * np.log(p / q))), float(-np.sum(p * np.log(p)))


def _critic(game: Game, path: str):
    """The end network's critic, ready to judge; None if its checkpoint's critic can't be rebuilt."""
    try:
        _, critic = Checkpoint.load(path).networks(game)
    except (RuntimeError, KeyError, ValueError):
        return None
    critic.eval()
    return critic


def _explained(values: list[float], returns: list[float]) -> float | None:
    """1 - Var(returns - values) / Var(returns): how much of the returns the critic explains."""
    spread = float(np.var(returns))
    if not values or spread == 0 or math.isnan(spread):
        return None
    return 1.0 - float(np.var(np.array(returns) - np.array(values))) / spread
