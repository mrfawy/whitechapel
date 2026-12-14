import threading
from collections.abc import Callable

from whitechapel.api.command_json import commandAsJson
from whitechapel.api.game_state_json import gameStateJson
from whitechapel.env.commands.command import Command
from whitechapel.play.seating import Seating
from whitechapel.play.session import Session


class Room:
    """A room's web game: a play session with both sides played at the client
    (`Seating.hotseat`), and the lock that keeps the server's threads (one per
    socket event) from reading or changing it at the same time. Every method
    takes the lock."""

    def __init__(self, roomId: str):
        self.id = roomId
        self.lock = threading.Lock()
        self._session = Session(Seating.hotseat())

    def newGame(self):
        """Start the room's game afresh."""
        session = Session(Seating.hotseat())
        with self.lock:
            self._session = session

    def state(self) -> dict:
        """The game's state, the `gameState` reply."""
        with self.lock:
            return gameStateJson(self._session, self.id)

    def commands(self) -> list[dict[str, str]]:
        """The legal commands of whoever acts now, as the `play` event takes them."""
        with self.lock:
            return [commandAsJson(command) for command in self._session.options()]

    def play(self, build: Callable[[Session], Command | None]) -> list[str] | None:
        """Play the command `build` makes from the session, with nothing moving
        in between. None: it built none (not its phase); otherwise why the
        session refused it (empty: played). A ValueError from `build` (an
        unknown spot, say) is the caller's."""
        with self.lock:
            command = build(self._session)
            if command is None:
                return None
            return self._session.play(command)
