import random

from whitechapel.agents import makePolicy
from whitechapel.core.game import Game
from whitechapel.core.policy import Policy
from whitechapel.core.side import Side
from whitechapel.core.turn_based_env import TurnBasedEnv
from whitechapel.train.diagnostics.agreement_job import AgreementJob
from whitechapel.train.diagnostics.game_seating import GameSeating
from whitechapel.train.diagnostics.probe_game import ProbeGame
from whitechapel.train.win_record import WinRecord

REFERENCE_SEEDS = 8_000_000_000  # the reference's own draws while it answers in another player's game
LIKELIEST_SEEDS = 9_000_000_000  # a scripted player's own draws for its likeliest move (a network needs none)


class AgreementCounter:
    """The agreement probe's observer of one game (a GameObserver): at each of
    its player's decisions, the player's likeliest move next to the
    reference's, which is only asked (its own random stream, as imitation asks
    a teacher, game_recorder.py), counted by the kind of the reference's move
    (Game.actionKind): agreements over decisions, as a WinRecord per kind."""

    def __init__(self, game: Game, seat: Side, player: Policy, reference: Policy, seed: int):
        self.game, self.seat, self.player, self.reference = game, seat, player, reference
        self.referenceRng = random.Random(REFERENCE_SEEDS + seed)
        self.likeliestRng = random.Random(LIKELIEST_SEEDS + seed)
        self.reference.startEpisode(self.referenceRng)
        self.kinds: dict[str, WinRecord] = {}

    def decide(self, env: TurnBasedEnv) -> None:
        likeliest, _ = self.player.topActions(env, 1, self.likeliestRng)[0]
        answer = self.reference.act(env, self.referenceRng)
        kind = self.game.actionKind(env, self.seat, answer)
        self.kinds[kind] = self.kinds.get(kind, WinRecord(0, 0)) + WinRecord(float(likeliest == answer), 1)

    def stepped(self, env: TurnBasedEnv) -> None:
        """Nothing to see after a step: only the decisions count."""


def countAgreements(game: Game, job: AgreementJob, seating: GameSeating) -> dict[str, WinRecord]:
    """One game's agreements by kind (a worker's job). A reference network
    answers with its likeliest move, as the player is judged by its own."""
    seat = seating.seat
    player = makePolicy(game, seat, job.games.player)
    reference = makePolicy(game, seat, job.reference, greedy=True)
    counter = AgreementCounter(game, seat, player, reference, seating.seed)
    ProbeGame(game, seating, player, reference.reads).play(counter)
    return counter.kinds
