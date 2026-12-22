from torch import nn

from whitechapel.agents import makePolicy
from whitechapel.core.game import Game
from whitechapel.core.observation_keys import EPISODE_END
from whitechapel.core.side import Side
from whitechapel.core.turn_based_env import TurnBasedEnv
from whitechapel.train.diagnostics.critic_game import CriticGame
from whitechapel.train.diagnostics.game_result import GameResult
from whitechapel.train.diagnostics.game_seating import GameSeating
from whitechapel.train.diagnostics.network_critic import criticOf, valueOf
from whitechapel.train.diagnostics.probe_game import ProbeGame
from whitechapel.train.diagnostics.return_target import ReturnTarget
from whitechapel.train.imitation.game_recorder import discountedReturns


class CriticRecorder:
    """The critic probe's observer of one game (a GameObserver): at each of its
    network's decisions, the observation and the network's own critic's value
    of it; after every step, what the seat was paid there, credited to its
    decision before (as training credits it), and whether the step ended a
    stretch of play (the env's shapingRestarts)."""

    def __init__(self, seat: Side, critic: nn.Module | None, gamma: float):
        self.seat, self.critic, self.gamma = seat, critic, gamma
        self.observations: list[dict] = []
        self.values: list[float] = []
        self.rewards: list[float] = []
        self.stretchEnds: set[int] = set()  # the decisions whose stretch ends before the seat's next decision
        self.result = GameResult.drawn

    def decide(self, env: TurnBasedEnv) -> None:
        observation = env.observe(self.seat)
        self.observations.append(observation)
        if self.critic is not None:
            self.values.append(valueOf(self.critic, observation))
        self.rewards.append(0.0)

    def stepped(self, env: TurnBasedEnv) -> None:
        end = env.infos[self.seat].get(EPISODE_END)
        if end is not None:
            self.result = GameResult.of(self.seat, end.winner)
        if not self.rewards:  # nothing to credit before the seat's first decision
            return
        self.rewards[-1] += env.rewards[self.seat]
        if env.shapingRestarts():
            self.stretchEnds.add(len(self.rewards) - 1)

    def recorded(self) -> CriticGame:
        """The game's decisions and the returns that followed each, by target."""
        returns = {
            ReturnTarget.everything: discountedReturns(self.rewards, self.gamma),
            ReturnTarget.outcome: [self.result.sign] * len(self.rewards),
            ReturnTarget.stretch: stretchReturns(self.rewards, self.stretchEnds, self.gamma),
        }
        return CriticGame.of(self.observations, self.values, returns)


def recordCriticGame(game: Game, network: str, seating: GameSeating) -> CriticGame:
    """One game of the critic probe's network (a worker's job)."""
    seat = seating.seat
    recorder = CriticRecorder(seat, criticOf(game, network), game.defaultRewards().gamma(seat))
    ProbeGame(game, seating, makePolicy(game, seat, network)).play(recorder)
    return recorder.recorded()


def stretchReturns(rewards: list[float], ends: set[int], gamma: float) -> list[float]:
    """Each decision's discounted return to the end of its stretch of play: the
    decisions in `ends` close one, and the last closes the game's."""
    returns, following = [], 0.0
    for index in reversed(range(len(rewards))):
        if index in ends:
            following = 0.0
        following = rewards[index] + gamma * following
        returns.append(following)
    return returns[::-1]
