from typing import Protocol


class MoveContext(Protocol):
    """What a Jack move is judged against, all of it public: where the officers
    stand and how many moves Jack has left. In a game, GameMoveContext answers it
    (track/game_move_context.py); a test passes its own."""

    def policeCrossings(self) -> frozenset[str]:
        """The ids of the crossings officers stand on."""
        ...

    def movesLeftAfterMove(self) -> int:
        """Jack's moves left once the move being made counts (the move track
        advances after JackMoved: MoveAdvanced, EscapeTheNight.move)."""
        ...
