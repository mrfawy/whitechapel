"""Each officer's colour, the same in every client: the pygame board and log
draw them (ui/palette.py), and the web client gets them in the game state."""

from whitechapel.env.components.track.actor_type import ActorType

OFFICER_COLORS = {
    ActorType.police_1: "red",
    ActorType.police_2: "blue",
    ActorType.police_3: "yellow",
    ActorType.police_4: "green",
    ActorType.police_5: "maroon",
}
