from typing import List, Optional

from commands.Command import Command
from components.graph.JackLocation import JackLocation
from components.graph.PoliceLocation import PoliceLocation


class BootstrapHell(Command):
    def __init__(self):
        super(Command, self).__init__()


class NightSetup(Command):
    """A night's setup, as entered at a physical board (GameOptions.setupEntered).

    police: the five officers' crossings, officer 1 first.
    murders: the murder spot (two on night 3, the double event; Jack escapes
      from the second).
    timeOfCrime: where the night starts on the move track, 1 (I) to 5 (V).
    hideout: Jack's hideout, on night 1 only, and only when Jack isn't reported.
    """

    def __init__(self, police: List[PoliceLocation], murders: List[JackLocation], timeOfCrime: int,
                 hideout: Optional[JackLocation] = None):
        super(Command, self).__init__()
        self.police = list(police)
        self.murders = list(murders)
        self.timeOfCrime = timeOfCrime
        self.hideout = hideout
