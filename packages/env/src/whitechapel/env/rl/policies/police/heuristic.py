from whitechapel.core.policy_registry import POLICIES
from whitechapel.env.components.graph.board_loader import loadBoard
from whitechapel.env.components.track.actor_type import officersBefore
from whitechapel.env.rl.game_facts import activeActor, officerCrossing
from whitechapel.env.rl.police_action_kind import PoliceActionKind
from whitechapel.env.rl.policies.game_view import GameView
from whitechapel.env.rl.policies.police.scripted_police import ScriptedPolice
from whitechapel.env.rl.reads import BELIEF
from whitechapel.env.rl.side import Side


@POLICIES.register(Side.police, "heuristic")
class HeuristicPolice(ScriptedPolice):
    """Plays from the belief, as the police may.

    Move: officers in order, each to the legal crossing with the most location
    belief on its adjacent spots, not counting spots covered by officers who moved
    before it this turn. Clues: arrest the most likely adjacent spot if its belief
    is >= `arrestAt`; otherwise search where Jack most likely passed
    (PoliceBelief.visitedShare)."""

    reads = frozenset({BELIEF})
    arrestAt = 0.3

    def move(self, env: GameView, moves: list[int]) -> int:
        """To the crossing watching the most belief that earlier officers don't."""
        belief, cs, target = (
            env.game.trackingFacade.belief.locationBelief(),
            loadBoard().crossingSpots,
            env.encoding.police.target,
        )
        before = officersBefore(activeActor(env.game).actorType)
        covered = {s for officer in before for s in cs[officerCrossing(env.game, officer)]}
        return max(moves, key=lambda a: sum(belief[s] for s in cs[target(a)] if s not in covered))

    def clue(self, env: GameView, byKind: dict[PoliceActionKind, list[int]], legal: list[int]) -> int:
        """Arrest where Jack likely is, if likely enough; else search where he likely passed."""
        belief, target = env.game.trackingFacade.belief, env.encoding.police.target
        location = belief.locationBelief()
        arrests, searches = byKind[PoliceActionKind.arrest], byKind[PoliceActionKind.search]
        best = max(arrests, key=lambda a: location[target(a)]) if arrests else None
        if best is not None and location[target(best)] >= self.arrestAt:
            return best
        if searches:
            visited = belief.visitedShare()
            return max(searches, key=lambda a: visited[target(a)])
        return best if best is not None else legal[0]
