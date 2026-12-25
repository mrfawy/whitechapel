from dataclasses import dataclass


@dataclass(frozen=True)
class NoOptions:
    """The settings of a probe that has none."""
