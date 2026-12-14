from whitechapel.env.components.track.night_rules import NightRules

# the game's four nights, night 1 first (nights are numbered 0 to 3 in the code)
NIGHTS = (
    NightRules(coachMoves=3, alleyMoves=2),
    NightRules(coachMoves=2, alleyMoves=2),
    NightRules(coachMoves=2, alleyMoves=1, murders=2),
    NightRules(coachMoves=1, alleyMoves=1),
)
FIRST_NIGHT = 0  # the night Jack chooses his hideout (rulebook p. 11)
LAST_NIGHT = len(NIGHTS) - 1
NEW_CROSSINGS_PER_NIGHT = 2  # officers that may start off last night's crossings (rulebook p. 11, G7)
# the most tokens any night gives
MOST_COACH_MOVES = max(n.coachMoves for n in NIGHTS)
MOST_ALLEY_MOVES = max(n.alleyMoves for n in NIGHTS)
