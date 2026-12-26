"""One recorded game (a RecordingPlan's game g), played in whichever process
asks: a recording plays its games in worker processes."""

import random

import numpy as np

from thoth.agents import makePolicy
from thoth.core.game import Game
from thoth.core.observed import Observed
from thoth.core.represented_side import RepresentedSide
from thoth.core.returns import discountedReturns
from thoth.core.seats import learnerSeat
from thoth.train.imitation.recorded_game import RecordedGame
from thoth.train.imitation.recording_plan import RecordingPlan

KEEP_STREAM = 1  # which decisions are kept: their own random stream of the game's seed
LABEL_SEEDS = 7_000_000_000  # the teacher's own draws while it labels another player's game


class GameRecorder:
    """Game `index` of a plan: its player against its opponent (the plan's
    opponents in turn), on seed `plan.seed + index`, the side's kept decisions
    labelled by the teacher; in a symmetric game the player takes either seat,
    drawn from the game's seed as in training (core/seats.py). Each kept
    decision is the network's observation through the plan's representations
    (the critic's parts included), its label the choice that plays the
    teacher's move. The env runs what that representation and every policy in
    it reads."""

    def __init__(self, game: Game, plan: RecordingPlan, index: int):
        self.plan, self.seed = plan, plan.seed + index
        self.seat = seat = learnerSeat(game, plan.side, self.seed)  # the plan's side, or a symmetric game's either
        self.teacher = makePolicy(game, seat, plan.teacher)
        self.player = self.teacher if plan.teacherPlays else makePolicy(game, seat, plan.player)
        opponent = makePolicy(game, seat.opponent, plan.opponents[index % len(plan.opponents)])
        self.players = {seat: self.player, seat.opponent: opponent}
        self.represented = RepresentedSide(plan.side, plan.representations)
        reads = [p.reads for p in (self.teacher, *self.players.values())]
        self.env = game.env(game.episodes[-1], self.represented.reads.union(*reads), plan.rewards)
        self.gamma = (plan.rewards or game.defaultRewards()).gamma(plan.side)
        self.keeps = np.random.default_rng([self.seed, KEEP_STREAM])
        self.labelRng = random.Random(LABEL_SEEDS + self.seed)

    def play(self) -> RecordedGame:
        """The whole game: each kept decision's observation and label (asked on
        the position the move was played in), and the return that followed it."""
        taken, rewards = self._decisions()
        returns = discountedReturns(rewards, self.gamma)
        kept = [(o, a, v) for (o, a), v in zip(taken, returns, strict=True) if o is not None]
        return RecordedGame.of([o for o, _, _ in kept], [a for _, a, _ in kept], [v for _, _, v in kept])

    def _decisions(self) -> tuple[list[tuple[dict | None, int]], list[float]]:
        """Each of the side's decisions, its observation if kept (None if not)
        with its label, and the reward that followed it (each reward credited to
        the side's decision before it)."""
        env, side = self.env, self.seat
        env.reset(seed=self.seed)
        rng = random.Random(self.seed)
        for s in env.possible_agents:  # the first side's episode starts first, as in every played game
            self.players[s].startEpisode(rng)
        if self.player is not self.teacher:  # it labels another player's game, from the game's label stream
            self.teacher.startEpisode(self.labelRng)
        taken: list[tuple[dict | None, int]] = []
        rewards: list[float] = []
        while not all(env.terminations.values()):
            mover = env.agent_selection
            observed = self._kept() if mover == side else None
            action = self.players[mover].act(env, rng)
            if mover == side:
                label = observed.indexOf(self._label(action)) if observed is not None else action
                taken.append((None if observed is None else observed.observation, label))
                rewards.append(0.0)
            env.step(action)
            if rewards:
                rewards[-1] += env.rewards[side]
        return taken, rewards

    def _kept(self) -> Observed | None:
        """The side's decision now as the network sees it, if this decision is kept."""
        if self.keeps.random() >= self.plan.keep:
            return None
        return self.represented.trainingObserved(self.env, self.seat)

    def _label(self, action: int) -> int:
        """What the teacher does here: its own move when it plays, else its answer."""
        return action if self.player is self.teacher else self.teacher.act(self.env, self.labelRng)


def recordGame(game: Game, plan: RecordingPlan, index: int) -> RecordedGame:
    """Game `index` of the plan (a worker's job)."""
    return GameRecorder(game, plan, index).play()
