from enum import Enum


class ConnectFourSeat(str, Enum):
    """Connect Four's seats; red moves first. A str enum, so it is also a PettingZoo agent id."""

    red = "red"
    yellow = "yellow"

    @property
    def opponent(self) -> "ConnectFourSeat":
        return ConnectFourSeat.yellow if self is ConnectFourSeat.red else ConnectFourSeat.red
