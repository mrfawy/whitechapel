"""The move track (rulebook pp. 12, 18). Jack's pawn starts on the Time of the
Crime, one of the numerals V IV III II I before square 1, and moves one space
per move; once square 15 is used, he is out of moves.

Indices: V=0, IV=1, III=2, II=3, I=4, then squares 1..15 = 5..19.
"""

TIMES_OF_CRIME = (1, 2, 3, 4, 5)  # I to V
SQUARES_BEFORE_ONE = 5  # the numerals V IV III II I
LAST_SQUARE = 19  # the index of square 15
# Time of the Crime each night: weights for killing at I, II, III, IV, V. Killing at
# I leaves Jack 15 moves; each later numeral adds one (rulebook p. 12; doc/rl-review.md
# G5). Mostly I keeps training lean.
TIME_OF_CRIME_WEIGHTS = (0.8, 0.05, 0.05, 0.05, 0.05)
COACH_LEGS = 2  # a coach is two legs in one turn, so it needs two moves left (rulebook p. 19)


def startIndex(timeOfCrime: int) -> int:
    """Where the pawn starts: on the Time of the Crime's numeral (1 = I ... 5 = V)."""
    return SQUARES_BEFORE_ONE - timeOfCrime


MOST_MOVES = LAST_SQUARE - startIndex(max(TIMES_OF_CRIME))  # a night from V: 19
