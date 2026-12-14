from whitechapel.env.components.graph.jack_location import JackLocation
from whitechapel.env.components.graph.police_location import PoliceLocation
from whitechapel.env.components.track.actor_type import ActorType
from whitechapel.env.components.track.belief.police_belief import PoliceBelief
from whitechapel.env.components.track.public_record_tracker import PublicRecordTracker
from whitechapel.env.engine import Engine


class GameFacts:
    """What a client reads of a session's game (`Session.facts`), read-only:
    the night, the move track and Jack's tokens, the officers, the public
    record, the police belief, and Jack and his hideout where the engine
    knows them."""

    def __init__(self, game: Engine):
        self._tf = game.trackingFacade

    @property
    def night(self) -> int:
        """The night, from 0 (the first) to 3."""
        return self._tf.getNight()

    @property
    def moveTrack(self) -> int:
        """Jack's square on the move track (0 before the night's setup)."""
        return self._tf.getMove()

    @property
    def movesLeft(self) -> int:
        return self._tf.movesLeft()

    @property
    def coachLeft(self) -> int:
        return self._tf.tokens().coach

    @property
    def alleyLeft(self) -> int:
        return self._tf.tokens().alley

    @property
    def actor(self) -> ActorType | None:
        """Who acts: Jack, or the officer whose turn it is (None before the first night's setup)."""
        active = self._tf.getActiveActor()
        return active.actorType if active else None

    @property
    def jackSpot(self) -> JackLocation | None:
        """Where Jack is, when the engine knows it."""
        return self._tf.getJackLoc()

    @property
    def hideout(self) -> JackLocation | None:
        """Jack's hideout, when the engine knows it."""
        return self._tf.getJackGoal()

    @property
    def policePositions(self) -> dict[ActorType, PoliceLocation]:
        """Each officer's crossing (none before the first night's setup)."""
        return self._tf.policePositions()

    @property
    def publicRecord(self) -> PublicRecordTracker:
        """What everyone at the table has seen: crime scenes, clues, empty searches, failed arrests."""
        return self._tf.publicRecord

    @property
    def beliefMisfits(self) -> int:
        """How many moves and search or arrest results the police belief found no
        route of Jack to fit, and so left out: against a Jack mirrored from the
        board, each is likely a mistake in what was entered."""
        return self._tf.belief.depletions()

    @property
    def belief(self) -> PoliceBelief:
        """The police's belief about Jack's location and hideout."""
        return self._tf.belief
