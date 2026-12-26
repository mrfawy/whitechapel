from dataclasses import dataclass


@dataclass(frozen=True)
class Observed:
    """A side's decision as its networks see it: the network's observation, and
    its choices there, each its index -> the game's action
    (core/represented_side.py)."""

    observation: dict
    choices: dict[int, int]

    def gameAction(self, index: int) -> int:
        """The game's action a choice plays; ValueError for one that isn't legal here."""
        if index not in self.choices:
            raise ValueError(f"choice {index} isn't legal here: the legal ones are {sorted(self.choices)}")
        return self.choices[index]

    def indexOf(self, action: int) -> int:
        """The choice that plays the game's `action`; ValueError when none does."""
        for index, played in self.choices.items():
            if played == action:
                return index
        raise ValueError(f"no choice plays the game's action {action} here")
