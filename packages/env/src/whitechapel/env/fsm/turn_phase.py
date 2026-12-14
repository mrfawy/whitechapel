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
