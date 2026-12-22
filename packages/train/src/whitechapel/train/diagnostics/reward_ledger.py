from whitechapel.agents import makePolicy
from whitechapel.core.game import Game
from whitechapel.core.observation_keys import EPISODE_END, EVENT_REWARD, OUTCOME_REWARD, SHAPING
from whitechapel.core.side import Side
from whitechapel.core.turn_based_env import TurnBasedEnv
from whitechapel.train.diagnostics.game_result import GameResult
from whitechapel.train.diagnostics.game_rewards import EVENTS, OUTCOME, GameRewards
from whitechapel.train.diagnostics.game_seating import GameSeating
from whitechapel.train.diagnostics.probe_game import ProbeGame


class RewardLedger:
    """The reward breakdown's observer of one game (a GameObserver): after
    every step, what the seat was paid there, by term. The outcome and the event
    rewards are the env's infos; the shaping is recomputed for each part of the
    seat's potential exactly as TurnBasedEnv pays it: gamma * phi(now) -
    phi(at the seat's last decision) when the seat is next to move, and
    -phi(at its last decision) where a stretch of play or the game ends (phi is
    0 there), after which nothing counts until its next decision."""

    def __init__(self, seat: Side):
        self.seat = seat
        self.terms: dict[str, float] = {OUTCOME: 0.0, EVENTS: 0.0}
        self.before: dict[str, float] | None = None  # the parts at the seat's last decision, while they count
        self.paid = 0.0
        self.shapingPaid = 0.0
        self.result = GameResult.drawn

    def decide(self, env: TurnBasedEnv) -> None:
        self.before = env.potentialParts(self.seat)

    def stepped(self, env: TurnBasedEnv) -> None:
        info = env.infos[self.seat]
        self.paid += env.rewards[self.seat]
        self.shapingPaid += info.get(SHAPING, 0.0)
        self._add({OUTCOME: info.get(OUTCOME_REWARD, 0.0), EVENTS: info.get(EVENT_REWARD, 0.0)})
        if EPISODE_END in info:
            self.result = GameResult.of(self.seat, info[EPISODE_END].winner)
        self._shape(env)

    def rewards(self) -> GameRewards:
        """The game's rewards by term, once it is over."""
        return GameRewards(self.result, dict(self.terms), self.paid, self.shapingPaid)

    def _shape(self, env: TurnBasedEnv) -> None:
        if self.before is None:
            return
        if env.shapingRestarts() or all(env.terminations.values()):
            self._add({name: -value for name, value in self.before.items()})
            self.before = None
        elif env.agent_selection == self.seat:
            now, gamma = env.potentialParts(self.seat), env.rewardSettings.gamma(self.seat)
            names = dict.fromkeys([*self.before, *now])
            self._add({name: gamma * now.get(name, 0.0) - self.before.get(name, 0.0) for name in names})

    def _add(self, amounts: dict[str, float]) -> None:
        for name, amount in amounts.items():
            self.terms[name] = self.terms.get(name, 0.0) + amount


def ledgerOf(game: Game, player: str, seating: GameSeating) -> GameRewards:
    """One game's rewards by term (a worker's job)."""
    seat = seating.seat
    ledger = RewardLedger(seat)
    ProbeGame(game, seating, makePolicy(game, seat, player)).play(ledger)
    return ledger.rewards()
