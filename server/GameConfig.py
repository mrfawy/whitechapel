JACK_LOOP_TO_CLUE = True

MONT_CARLO_ITERATIONS = 10
MAX_BEHIND_JACK_TO_LOSE = 2

# Time of the Crime each night: weights for killing at I, II, III, IV, V.
# Killing at I leaves Jack 15 moves; each later numeral adds one (rulebook p. 12;
# doc/rl-review.md G5). Mostly I keeps training lean.
TIME_OF_CRIME_WEIGHTS = [0.8, 0.05, 0.05, 0.05, 0.05]
