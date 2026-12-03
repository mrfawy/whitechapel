"""Every colour the pygame client draws with (doc/rl-review.md R12).

The map is mostly brown and yellow, so markers are strong, saturated colours
drawn with a dark or white outline (ui.shapes.marker, ui.shapes.ring), never
flat orange or green. Plain data: the engine reads the officers' colours too
(the web client gets them in the game state)."""

from components.track.actor_type import ActorType

OUTLINE_DARK = (20, 16, 24)
OUTLINE_LIGHT = (250, 250, 250)
WHITE = (255, 255, 255)  # numbers on markers, the active officer's ring
BACKGROUND = "black"  # behind the board image

# ---------- the board ----------

CLICKABLE = (186, 85, 255)  # violet ring: a place you can click now
SUGGESTED = (255, 255, 255)  # thick white ring: the policy's suggestion
CRIME = (178, 16, 48)  # crimson: a crime scene tonight (earlier nights: smaller, see-through)
HIDEOUT = (0, 158, 96)  # emerald: Jack's hideout (only where the engine knows it)
CLUE = (255, 255, 255)  # white: a clue (a white ring: an empty search)
FAILED_ARREST = (52, 56, 84)  # dark slate: a failed arrest
LOCATION_BELIEF = (230, 30, 60)  # see-through: where the police think Jack is
HIDEOUT_BELIEF = (0, 190, 170)  # see-through teal: where they think his hideout is
LABEL_BOX = OUTLINE_DARK  # behind a number on the board (a belief's probability, a suggestion's rank)

# each officer in its own colour, on the board and in the log
OFFICER_COLORS = {
    ActorType.police_1: "red",
    ActorType.police_2: "blue",
    ActorType.police_3: "yellow",
    ActorType.police_4: "green",
    ActorType.police_5: "maroon",
}

# what the board's marks mean, for the panel's legend: (draw as, colour, text)
LEGEND = [
    ("belief", LOCATION_BELIEF, "belief: Jack's location"),
    ("belief", HIDEOUT_BELIEF, "belief: hideout"),
    ("marker", CRIME, "crime scene"),
    ("marker", CLUE, "clue"),
    ("ring", CLUE, "empty search"),
    ("marker", FAILED_ARREST, "failed arrest"),
    ("marker", HIDEOUT, "Jack's hideout (when known)"),
]

# ---------- the panel ----------

PANEL_BACKGROUND = (24, 24, 28)
TEXT = (230, 230, 230)
DIM = (150, 150, 160)  # secondary text, the legend, rules
PROMPT = (255, 210, 90)  # gold: what to do now
JACK = (255, 140, 0)  # Jack's lines in the header
BANNER = (190, 90, 0)  # behind what to tell the police at the board
ERROR = (255, 120, 120)  # why a move was refused

# the running log: Jack's lines, the night headers; officers in their OFFICER_COLORS
LOG_JACK = "orange"
LOG_NIGHT = "white"

# buttons (ui/client/button_tone.py): primary for a main action or a picked option
BUTTON_NORMAL = (52, 58, 70)
BUTTON_PRIMARY = (40, 110, 70)
BUTTON_WARN = (120, 50, 50)
BUTTON_OFF = (38, 38, 44)  # a button that can't be pressed now
BUTTON_TEXT = (235, 235, 235)
BUTTON_TEXT_OFF = (110, 110, 120)
