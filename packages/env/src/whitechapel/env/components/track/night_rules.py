from dataclasses import dataclass


@dataclass(frozen=True)
class NightRules:
    """What one night gives Jack: his coach and alley tokens (rulebook pp. 19-20),
    and on night 3 the double event (two murders, the police act first, p. 21)."""

    coachMoves: int
    alleyMoves: int
    murders: int = 1  # 2 on night 3, the double event (p. 21)

    @property
    def doubleEvent(self) -> bool:
        return self.murders > 1
