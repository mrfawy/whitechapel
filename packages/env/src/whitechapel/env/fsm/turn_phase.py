from enum import Enum


class TurnPhase(str, Enum):
    """Where in a turn the game waits (Game.phase: each state answers its own).
    The values go over the web client's socket, so they never change."""

    setup = "setup"  # the night waits for its setup (entered at the tool)
    jackMoves = "jackMoves"  # Jack's turn
    jackCoach = "jackCoach"  # Jack's coach, its second leg
    jackDeclares = "jackDeclares"  # Jack on his hideout after a normal move: declare his escape or stay silent
    policeMove = "policeMove"  # an officer moves
    policeClues = "policeClues"  # an officer searches or arrests
    policeSearching = "policeSearching"  # an officer searches on after an empty search (no arrest now)
    over = "over"  # the game is over (a play session's single night, too)

    @property
    def jackActs(self) -> bool:
        """Jack's turn: he moves, takes his coach's second leg, or declares."""
        return self in (TurnPhase.jackMoves, TurnPhase.jackCoach, TurnPhase.jackDeclares)

    @property
    def officerChecks(self) -> bool:
        """An officer looks for clues: a search or an arrest (only searches after an empty one)."""
        return self in (TurnPhase.policeClues, TurnPhase.policeSearching)
