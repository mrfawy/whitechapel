from enum import Enum


class Phase(str, Enum):
    """Where a session's game is, as far as a client tells them apart
    (`Session.phase`)."""

    setup = "setup"  # the night waits for its setup (entered at the tool)
    jackMoves = "jackMoves"  # Jack's turn
    jackCoach = "jackCoach"  # Jack's coach, its second leg
    jackDeclares = "jackDeclares"  # Jack on his hideout after a normal move: declare his escape or stay silent
    policeMove = "policeMove"  # an officer moves
    policeClues = "policeClues"  # an officer searches or arrests
    policeSearching = "policeSearching"  # an officer searches on after an empty search (no arrest now)
    over = "over"  # the game (or a single-night session's night) is over
