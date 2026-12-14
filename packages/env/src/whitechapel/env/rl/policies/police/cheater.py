from whitechapel.core.policy_registry import POLICIES
from whitechapel.env.components.graph.board_loader import loadBoard
from whitechapel.env.components.track.actor_type import OFFICERS
from whitechapel.env.rl.game_facts import activeActor
from whitechapel.env.rl.police_action_kind import PoliceActionKind
from whitechapel.env.rl.policies.game_view import GameView
from whitechapel.env.rl.policies.police.scripted_police import ScriptedPolice
from whitechapel.env.rl.side import Side


@POLICIES.register(Side.police, "cheater")
class CheaterPolice(ScriptedPolice):
    """Never a player: police that know what the police can't, Jack's spot
    and his hideout. A league names it as the police's benchmark (never in
    their pool): the upper line its police are measured against, how far play
    from the belief is from play with near-perfect knowledge. A warm-up may name
    it as the police's teacher, copied in rounds on the new network's own
    positions (DAgger, doc/imitation-learning.md). It breaks the rule that a
    policy reads only what its side knows, which is why it only measures and
    teaches.

    Move: officers in order, each to the legal crossing nearest its post on
    Jack's shortest way home: the first officer's post is Jack's spot, the last
    one's his hideout, the others' spread evenly between, so they close in and
    cut him off. Clues: arrest Jack when an officer is next to him, never an
    empty spot; otherwise search the adjacent spot nearest to him."""

    def move(self, env: GameView, moves: list[int]) -> int:
        """To the crossing nearest the officer's post on Jack's way home."""
        known = _jackAndHome(env)
        if known is None:  # before Jack has chosen: no knowledge to use
            return moves[0]
        post, target = self._post(env, *known), env.encoding.police.target
        return min(moves, key=lambda a: loadBoard().crossingDistances[target(a), post])

    def clue(self, env: GameView, byKind: dict[PoliceActionKind, list[int]], legal: list[int]) -> int:
        """Arrest Jack when next to him, never an empty spot; else search nearest him."""
        searches, target = byKind[PoliceActionKind.search], env.encoding.police.target
        fallback = searches[0] if searches else legal[0]  # anything but a wasted arrest
        known = _jackAndHome(env)
        if known is None:
            return fallback
        jack = known[0]
        arrests = [a for a in byKind[PoliceActionKind.arrest] if target(a) == jack]
        if arrests:
            return arrests[0]
        if searches:
            return min(searches, key=lambda a: loadBoard().spotDistances[target(a), jack])
        return fallback

    @staticmethod
    def _post(env: GameView, jack: int, home: int) -> int:
        """The active officer's post: a spot on Jack's shortest way home, the
        first officer's at Jack, the last one's at the hideout."""
        dist = loadBoard().spotDistances
        way = sorted(
            (s for s in range(len(dist)) if dist[jack, s] + dist[s, home] == dist[jack, home]),
            key=lambda s: (dist[jack, s], s),
        )
        active = activeActor(env.game).actorType
        rank = OFFICERS.index(active) if active in OFFICERS else 0
        return way[round(rank * (len(way) - 1) / (len(OFFICERS) - 1))]


def _jackAndHome(env: GameView) -> tuple[int, int] | None:
    """Jack's spot and his hideout (what the police can't know); None before he has both."""
    trackingFacade = env.game.trackingFacade
    jack, goal = trackingFacade.jackLocation(), trackingFacade.hideout()
    return None if jack is None or goal is None else (jack.idx, goal.idx)
