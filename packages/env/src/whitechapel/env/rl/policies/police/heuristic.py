import random

from whitechapel.core.policy_registry import POLICIES
from whitechapel.core.scripted_policy import ScriptedPolicy
from whitechapel.env.components.graph.board_loader import loadBoard
from whitechapel.env.components.track.actor_type import OFFICERS
from whitechapel.env.rl.game_facts import activeActor, officerCrossing
from whitechapel.env.rl.police_action_kind import PoliceActionKind
from whitechapel.env.rl.policies.game_view import GameView
from whitechapel.env.rl.reads import BELIEF
from whitechapel.env.rl.side import Side


@POLICIES.register(Side.police, "heuristic")
class HeuristicPolice(ScriptedPolicy[GameView]):
    """Plays from the belief, as the police may.

    Move: officers in order, each to the legal crossing with the most location
    belief on its adjacent spots, not counting spots covered by officers who moved
    before it this turn. Clues: arrest the most likely adjacent spot if its belief
    is >= `arrestAt`; otherwise search where Jack most likely passed
    (BeliefTracker.visitedShare)."""

    reads = frozenset({BELIEF})
    arrestAt = 0.3

    def __init__(self, side: Side = Side.police):
        super().__init__(side)

    def act(self, env: GameView, rng: random.Random) -> int:
        legal = env.legalActions()
        enc, tf = env.encoding, env.game.trackingFacade
        bt = tf.belief
        belief = bt.locBeliefVector()
        cs = loadBoard().crossingSpots
        rng.shuffle(legal)  # random among equals

        def ofKind(kind: PoliceActionKind) -> list[int]:
            return [a for a in legal if enc.policeActionKind(a) == kind]

        def beliefAt(a: int) -> float:
            return belief[enc.policeTarget(a)]

        moves = ofKind(PoliceActionKind.move)
        if moves:
            active = activeActor(env.game).actorType
            before = OFFICERS[: OFFICERS.index(active)] if active in OFFICERS else []
            covered = {s for officer in before for s in cs[officerCrossing(env.game, officer)]}
            return max(moves, key=lambda a: sum(belief[s] for s in cs[enc.policeTarget(a)] if s not in covered))

        arrests = ofKind(PoliceActionKind.arrest)
        if arrests:
            best = max(arrests, key=beliefAt)
            if beliefAt(best) >= self.arrestAt:
                return best
        searches = ofKind(PoliceActionKind.search)
        if searches:
            visited = bt.visitedShare()
            return max(searches, key=lambda a: visited[enc.policeTarget(a)])
        return max(arrests, key=beliefAt) if arrests else legal[0]
