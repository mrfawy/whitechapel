from enum import Enum


class ConnectFourSide(str, Enum):
    """Connect Four's seats: red moves first (PettingZoo's player_0), yellow
    second (its player_1); a str enum, so also a PettingZoo agent id."""

    red = "red"
    yellow = "yellow"

    @property
    def opponent(self) -> "ConnectFourSide":
        return ConnectFourSide.yellow if self is ConnectFourSide.red else ConnectFourSide.red
