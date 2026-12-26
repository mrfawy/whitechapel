from dataclasses import dataclass

DEFAULT_REPRESENTATION = "default"  # what every game registers for each side: its own modelling


@dataclass(frozen=True)
class RepresentationNames:
    """Which representations a player's networks read, by their registered
    names (core/representation_registry.py): the actor's and the critic's."""

    actor: str = DEFAULT_REPRESENTATION
    critic: str = DEFAULT_REPRESENTATION

    @property
    def isDefault(self) -> bool:
        """Whether both are the game's own."""
        return self == RepresentationNames()
