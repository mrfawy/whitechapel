from whitechapel.env.components.graph.jack_location import JackLocation
from whitechapel.env.components.graph.police_location import PoliceLocation
from whitechapel.env.components.track.actor import Actor
from whitechapel.env.components.track.actor_type import ActorType
from whitechapel.env.components.track.jack_tokens import JackTokens
from whitechapel.env.components.track.move_kind import MoveKind
from whitechapel.env.components.track.public_record_tracker import PublicRecordTracker
from whitechapel.env.engine import Engine
from whitechapel.env.fsm.turn_phase import TurnPhase
from whitechapel.env.rl.game_facts import activeActor


class PublicView:
    """What everyone at the table knows of a game (rulebook pp. 15-19): where the
    officers stand, Jack's moves and tokens left, the night, the turn's phase and
    who acts, Jack's last kind of move (the move track), and the public record
    of crime scenes, clues, empty searches and failed arrests. A view reads the
    game as it is now; its methods are all a representation may ask."""

    def __init__(self, game: Engine):
        self._game = game

    def officers(self) -> dict[ActorType, PoliceLocation]:
        """Where each officer on the board stands."""
        return self._game.trackingFacade.policePositions()

    def movesLeft(self) -> int:
        return self._game.trackingFacade.movesLeft()

    def tokens(self) -> JackTokens:
        """Jack's coach and alley tokens left."""
        return self._game.trackingFacade.tokens()

    def night(self) -> int:
        return self._game.trackingFacade.night()

    def phase(self) -> TurnPhase:
        return self._game.phase()

    def actor(self) -> Actor:
        """Who acts now: Jack or an officer."""
        return activeActor(self._game)

    def lastMoveKind(self) -> MoveKind | None:
        """The kind of Jack's last move, as the move track shows it; None before his first."""
        return self._game.trackingFacade.lastMoveKind()

    def record(self) -> PublicRecordTracker:
        """The public record: crime scenes, clues, empty searches and failed arrests."""
        return self._game.trackingFacade.publicRecord

    def choosableSpots(self) -> list[JackLocation]:
        """The spots the active officer may search or arrest at now."""
        return self._game.choosableSpots()

    def searchedSpots(self) -> list[JackLocation]:
        """The spots the active officer has searched this turn."""
        return self._game.searchedSpots()
