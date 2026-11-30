"""The board's colours (doc/rl-review.md R12). The map is mostly brown and
yellow, so markers are strong, saturated colours drawn with a dark or white
outline (ui.utils.marker, ui.utils.ring), never flat orange or green."""

OUTLINE_DARK = (20, 16, 24)
OUTLINE_LIGHT = (250, 250, 250)

CLICKABLE = (186, 85, 255)  # violet ring: a place you can click now
SUGGESTED = (255, 255, 255)  # thick white ring: the policy's suggestion
CRIME = (178, 16, 48)  # crimson: a crime scene tonight (earlier nights: smaller, see-through)
HIDEOUT = (0, 158, 96)  # emerald: Jack's hideout (only where the engine knows it)
CLUE = (255, 255, 255)  # white: a clue (a white ring: an empty search)
FAILED_ARREST = (52, 56, 84)  # dark slate: a failed arrest
LOCATION_BELIEF = (230, 30, 60)  # see-through: where the police think Jack is
HIDEOUT_BELIEF = (0, 190, 170)  # see-through teal: where they think his hideout is

# what the board's marks mean, for the panels' legends: (draw as, colour, text)
LEGEND = [
    ("belief", LOCATION_BELIEF, "police belief: Jack's location"),
    ("belief", HIDEOUT_BELIEF, "police belief: hideout"),
    ("marker", CRIME, "crime scene"),
    ("marker", CLUE, "clue"),
    ("ring", CLUE, "empty search"),
    ("marker", FAILED_ARREST, "failed arrest"),
    ("marker", HIDEOUT, "Jack's hideout (when known)"),
]
