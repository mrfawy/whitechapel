from dataclasses import dataclass

from whitechapel.core.policy import Policy
from whitechapel.env.rl.side import Side
from whitechapel.play.seat import Seat


@dataclass(frozen=True)
class SeatAssignment:
    """Who plays one side of a session, and the policy that moves for it (a
    policy seat) or suggests to it (a human seat)."""

    seat: Seat
    policy: Policy | None = None

    def check(self, side: Side) -> None:
        """Raises ValueError unless the seat and its policy fit `side`."""
        if self.seat == Seat.policy and self.policy is None:
            raise ValueError(f"a policy seat needs a policy ({side.value})")
        if self.seat == Seat.mirrored and self.policy is not None:
            raise ValueError(f"a mirrored seat is played outside the tool: no policy ({side.value})")
        if self.policy is not None and self.policy.side != side:
            raise ValueError(f"{self.policy} doesn't play {side.value}")
