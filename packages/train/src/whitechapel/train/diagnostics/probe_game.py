import random

from whitechapel.agents import makePolicy
from whitechapel.core.game import Game
from whitechapel.core.policy import Policy
from whitechapel.core.turn_based_env import TurnBasedEnv
from whitechapel.train.diagnostics.game_observer import GameObserver
from whitechapel.train.diagnostics.game_seating import GameSeating


class ProbeGame:
    """One game of a probe, played in whichever process asks: its player on the
    seating's seat (a network sampling, as in training) against the seating's
    opponent, with an observer told of each of the player's decisions and of
    every step. The env runs what both seats' observations read (the critic's
    privileged part included), what both players read, and `reads` (what the
    observer's own policies read)."""

    def __init__(self, game: Game, seating: GameSeating, player: Policy, reads: frozenset[str] = frozenset()):
        self.seating = seating
        opponent = makePolicy(game, seating.seat.opponent, seating.opponent)
        self.players = {seating.seat: player, seating.seat.opponent: opponent}
        needed = [game.observationReads(s) for s in game.sides] + [player.reads, opponent.reads, reads]
        self.env: TurnBasedEnv = game.env(game.episodes[-1], frozenset().union(*needed))

    def play(self, observer: GameObserver) -> None:
        """Play the game to its end, as every played game is: one
        random.Random(seed) starts the players' episodes, in the game's order of
        seats, and draws their moves."""
        env, seat = self.env, self.seating.seat
        env.reset(seed=self.seating.seed)
        rng = random.Random(self.seating.seed)
        for side in env.possible_agents:
            self.players[side].startEpisode(rng)
        while not all(env.terminations.values()):
            mover = env.agent_selection
            if mover == seat:
                observer.decide(env)
            env.step(self.players[mover].act(env, rng))
            observer.stepped(env)
