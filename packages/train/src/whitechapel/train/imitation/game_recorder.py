"""One recorded game (a RecordingPlan's game g), played in whichever process
asks: a recording plays its games in worker processes."""

import random

import numpy as np

from whitechapel.agents import makePolicy
from whitechapel.core.game import Game
from whitechapel.train.imitation.recorded_game import RecordedGame
from whitechapel.train.imitation.recording_plan import RecordingPlan

KEEP_STREAM = 1  # which decisions are kept: their own random stream of the game's seed
LABEL_SEEDS = 7_000_000_000  # the teacher's own draws while it labels another player's game


class GameRecorder:
    """Game `index` of a plan: its player on one of the population's seats (in
    turn) against its opponent (the plan's opponents in turn), on seed
    `plan.seed + index`, the player's kept decisions labelled by the teacher.
    The env runs what either seat's observation reads (the critic's privileged
    part included) and what every policy in it reads."""

    def __init__(self, game: Game, plan: RecordingPlan, index: int):
        self.plan, self.seed = plan, plan.seed + index
        seats = plan.population.seats
        self.side = side = seats[index % len(seats)]
        self.teacher = makePolicy(game, side, plan.teacher)
        self.player = self.teacher if plan.teacherPlays else makePolicy(game, side, plan.player)
        opponent = makePolicy(game, side.opponent, plan.opponents[(index // len(seats)) % len(plan.opponents)])
        self.players = {side: self.player, side.opponent: opponent}
        reads = [game.observationReads(s) for s in game.sides] + [
            p.reads for p in (self.teacher, *self.players.values())
        ]
        self.env = game.env(game.episodes[-1], frozenset().union(*reads))
        self.keeps = np.random.default_rng([self.seed, KEEP_STREAM])
        self.labelRng = random.Random(LABEL_SEEDS + self.seed)

    def play(self) -> RecordedGame:
        """The whole game: each kept decision's observation and label (asked on
        the position the move was played in), and the return that followed it."""
        taken, rewards = self._decisions()
        returns = discountedReturns(rewards, self.plan.gamma)
        kept = [(o, a, v) for (o, a), v in zip(taken, returns, strict=True) if o is not None]
        return RecordedGame.of([o for o, _, _ in kept], [a for _, a, _ in kept], [v for _, _, v in kept])

    def _decisions(self) -> tuple[list[tuple[dict | None, int]], list[float]]:
        """Each of the player's decisions, its observation if kept (None if not)
        with its label, and the reward that followed it (each reward credited to
        the player's decision before it)."""
        env, side = self.env, self.side
        env.reset(seed=self.seed)
        rng = random.Random(self.seed)
        for s in env.possible_agents:  # the first side's episode starts first, as in every played game
            self.players[s].startEpisode(rng)
        taken: list[tuple[dict | None, int]] = []
        rewards: list[float] = []
        while not all(env.terminations.values()):
            mover = env.agent_selection
            observation = self._kept() if mover == side else None
            action = self.players[mover].act(env, rng)
            if mover == side:
                taken.append((observation, self._label(action) if observation is not None else action))
                rewards.append(0.0)
            env.step(action)
            if rewards:
                rewards[-1] += env.rewards[side]
        return taken, rewards

    def _kept(self) -> dict | None:
        """The player's observation now, if this decision is kept."""
        if self.keeps.random() >= self.plan.keep:
            return None
        observation = self.env.observe(self.side)
        if not isinstance(observation, dict):
            raise TypeError(f"the observations are dicts, not {type(observation).__name__}")
        return observation

    def _label(self, action: int) -> int:
        """What the teacher does here: its own move when it plays, else its answer."""
        return action if self.player is self.teacher else self.teacher.act(self.env, self.labelRng)


def recordGame(game: Game, plan: RecordingPlan, index: int) -> RecordedGame:
    """Game `index` of the plan (a worker's job)."""
    return GameRecorder(game, plan, index).play()


def discountedReturns(rewards: list[float], gamma: float) -> list[float]:
    """Each decision's return: its reward plus the discounted returns after it."""
    returns, following = [], 0.0
    for reward in reversed(rewards):
        following = reward + gamma * following
        returns.append(following)
    return returns[::-1]
