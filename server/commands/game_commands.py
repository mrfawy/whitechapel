from dataclasses import dataclass

from commands.command import Command
from components.graph.jack_location import JackLocation
from components.graph.police_location import PoliceLocation


@dataclass
class Noop(Command):
    """Nothing to do: what an actor who isn't acting now may play."""


@dataclass
class BootstrapHell(Command):
    """Draw the night's setup at random (training)."""


@dataclass
class NightSetup(Command):
    """A night's setup, as entered at a physical board (GameOptions.setupEntered).

    police: the five officers' crossings, officer 1 first.
    murders: the murder spot (two on night 3, the double event; Jack escapes
      from the second).
    timeOfCrime: where the night starts on the move track, 1 (I) to 5 (V).
    hideout: Jack's hideout, on night 1 only, and only when Jack isn't reported.
    """

    police: tuple[PoliceLocation, ...]
    murders: tuple[JackLocation, ...]
    timeOfCrime: int
    hideout: JackLocation | None = None
