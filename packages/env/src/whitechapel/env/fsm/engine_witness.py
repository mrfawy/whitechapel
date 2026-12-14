from whitechapel.env.commands.police_commands import PoliceArrest, PoliceSearch
from whitechapel.env.components.track.tracking_facade import TrackingFacade


class EngineWitness:
    """A Witness that knows Jack's trail: the engine moves him."""

    def __init__(self, trackingFacade: TrackingFacade):
        self.trackingFacade = trackingFacade

    def found(self, command: PoliceSearch | PoliceArrest) -> bool | None:
        if isinstance(command, PoliceArrest):
            return self.trackingFacade.jackLocation() == command.at
        return self.trackingFacade.isClue(command.at)
