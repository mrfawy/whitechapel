from dataclasses import dataclass

from whitechapel.core.policy import Policy
from whitechapel.env.fsm.game_mode import GameMode
from whitechapel.env.rl.side import Side
from whitechapel.play.seat import Seat
from whitechapel.play.seat_assignment import SeatAssignment


@dataclass(frozen=True)
class Seating:
    """Who sits where in a session, each side with its policy (doc/rl-review.md R12).

    The modes are seatings: `watch` (policy vs policy), `assistPolice` (human
    police vs mirrored Jack), `assistJack` (human Jack vs mirrored police),
    `hotseat` (human vs human: the web client's games)."""

    jack: SeatAssignment
    police: SeatAssignment

    def __post_init__(self) -> None:
        self.jack.check(Side.jack)
        self.police.check(Side.police)

    @classmethod
    def watch(cls, jackPolicy: Policy, policePolicy: Policy) -> "Seating":
        """Two policies play each other."""
        return cls(SeatAssignment(Seat.policy, jackPolicy), SeatAssignment(Seat.policy, policePolicy))

    @classmethod
    def assistPolice(cls, policePolicy: Policy | None = None) -> "Seating":
        """The person plays the police at a physical board; Jack is mirrored."""
        return cls(SeatAssignment(Seat.mirrored), SeatAssignment(Seat.human, policePolicy))

    @classmethod
    def assistJack(cls, jackPolicy: Policy | None = None) -> "Seating":
        """The person plays Jack at a physical board; the police are mirrored."""
        return cls(SeatAssignment(Seat.human, jackPolicy), SeatAssignment(Seat.mirrored))

    @classmethod
    def hotseat(cls) -> "Seating":
        """People play both sides at the tool (the web client)."""
        return cls(SeatAssignment(Seat.human), SeatAssignment(Seat.human))

    def seat(self, side: Side) -> Seat:
        return self._of(side).seat

    @property
    def policies(self) -> dict[Side, Policy]:
        """The sides that have a policy, and theirs."""
        given = {side: self._of(side).policy for side in Side}
        return {side: policy for side, policy in given.items() if policy is not None}

    @property
    def watching(self) -> bool:
        """Every side is a policy's: the person only watches."""
        return all(self.seat(side) == Seat.policy for side in Side)

    @property
    def jackKnown(self) -> bool:
        """Whether the engine knows where Jack is (not when he's mirrored)."""
        return self.jack.seat != Seat.mirrored

    @property
    def mode(self) -> GameMode:
        """How the game is driven: a mirrored Jack is reported, and any mirrored
        seat means the nights' setups are entered from the board."""
        if self.jack.seat == Seat.mirrored:
            return GameMode.reportedJack
        if Seat.mirrored in (self.jack.seat, self.police.seat):
            return GameMode.enteredSetup
        return GameMode.simulated

    def _of(self, side: Side) -> SeatAssignment:
        return self.jack if side == Side.jack else self.police
