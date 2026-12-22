from typing import Protocol

from whitechapel.research.contracts.diagnosis import Diagnosis
from whitechapel.research.contracts.unit import Unit


class Diagnostician(Protocol):
    """Why a population is or isn't improving, in plain findings."""

    def diagnose(self, unit: Unit) -> Diagnosis: ...
