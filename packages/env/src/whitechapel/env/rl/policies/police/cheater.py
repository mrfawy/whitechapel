import random

from whitechapel.env.components.track.actor_type import OFFICERS
from whitechapel.env.rl.game_facts import activeActor
from whitechapel.env.rl.police_action_kind import PoliceActionKind
from whitechapel.env.rl.policies import board
from whitechapel.env.rl.policies.base import Policy
from whitechapel.env.rl.policies.game_view import GameView
from whitechapel.env.rl.side import Side


class CheaterPolice(Policy):
    """A benchmark, never a player: police that know what the police can't,
    Jack's spot and his hideout. It is the line the league measures its police
    against (`Game.benchmarkBot`): how far play from the belief is from play
    with perfect knowledge. It breaks the rule that a policy reads only what its
    side knows, so it is kept out of the bots a league plays (policies/BENCHMARKS).

    Move: officers in order, each to the legal crossing nearest its post on
    Jack's shortest way home: the first officer's post is Jack's spot, the last
    one's his hideout, the others' spread evenly between, so they close in and
    cut him off. Clues: arrest Jack when an officer is next to him, never an
    empty spot; otherwise search the adjacent spot nearest to him."""

    def __init__(self):
        super().__init__(Side.police)

    def act(self, env: GameView, rng: random.Random) -> int:
        legal = env.legalActions()
        enc, tf = env.encoding, env.game.trackingFacade
        rng.shuffle(legal)  # random among equals
        jackLoc, goal = tf.getJackLoc(), tf.getJackGoal()
        if jackLoc is None or goal is None:  # before Jack has chosen: no knowledge to use
            return next((a for a in legal if enc.policeActionKind(a) != PoliceActionKind.arrest), legal[0])
        jack, home = jackLoc.idx, goal.idx
        dist = board.distances(env)

        def ofKind(kind: PoliceActionKind) -> list[int]:
            return [a for a in legal if enc.policeActionKind(a) == kind]

        moves = ofKind(PoliceActionKind.move)
        if moves:
            post = self._post(env, jack, home)
            toSpot = env.game.graphFacade.board.crossingDistances
            return min(moves, key=lambda a: toSpot[enc.policeTarget(a), post])
        arrests = [a for a in ofKind(PoliceActionKind.arrest) if enc.policeTarget(a) == jack]
        if arrests:
            return arrests[0]
        searches = ofKind(PoliceActionKind.search)
        if searches:
            return min(searches, key=lambda a: dist[enc.policeTarget(a), jack])
        return next((a for a in legal if enc.policeActionKind(a) != PoliceActionKind.arrest), legal[0])

    @staticmethod
    def _post(env: GameView, jack: int, home: int) -> int:
        """The active officer's post: a spot on Jack's shortest way home, the
        first officer's at Jack, the last one's at the hideout."""
        dist = board.distances(env)
        way = sorted(
            (s for s in range(len(dist)) if dist[jack, s] + dist[s, home] == dist[jack, home]),
            key=lambda s: (dist[jack, s], s),
        )
        active = activeActor(env.game).actorType
        rank = OFFICERS.index(active) if active in OFFICERS else 0
        return way[round(rank * (len(way) - 1) / (len(OFFICERS) - 1))]
