import threading
import time
from collections.abc import Callable

from whitechapel.api.room import Room

# how long a room nobody is in keeps its game: long enough to survive a page
# refresh, a dropped connection or a sleeping laptop next to the physical board
GRACE_SECONDS = 600.0


class Rooms:
    """The web server's games, one per room, and the room each socket plays in
    (the socket events name no room: a socket's room is the one it last started
    or asked about). Safe to use from many threads.

    A room closes once nobody has been in it for `graceSeconds`: rooms are
    checked whenever a game is started, looked up or joined, so no timer runs
    and memory holds only the rooms of the last few minutes."""

    def __init__(self, graceSeconds: float = GRACE_SECONDS, clock: Callable[[], float] = time.monotonic):
        self._lock = threading.Lock()  # guards the maps; each game has its room's lock
        self._rooms: dict[str, Room] = {}
        self._joined: dict[str, str] = {}  # socket id -> room id
        self._emptySince: dict[str, float] = {}  # room id -> when its last socket left
        self._grace = graceSeconds
        self._clock = clock

    def newGame(self, roomId: str) -> Room:
        """A new game in the room (its old one, if any, is dropped)."""
        with self._lock:
            self._closeAbandoned()
            room = self._rooms.get(roomId)
            if room is None:
                room = self._rooms[roomId] = Room(roomId)  # with a new game
                self._markIfEmpty(roomId)
                return room
        room.newGame()
        return room

    def find(self, roomId: str) -> Room | None:
        """The room's game; None if nobody started one there, or it closed."""
        with self._lock:
            self._closeAbandoned()
            return self._rooms.get(roomId)

    def join(self, socketId: str, roomId: str) -> str | None:
        """The socket plays in this room from now on; returns the room it left, if another."""
        with self._lock:
            self._closeAbandoned()
            left = self._joined.get(socketId)
            self._joined[socketId] = roomId
            self._emptySince.pop(roomId, None)
            if left is not None and left != roomId:
                self._markIfEmpty(left)
        return left if left != roomId else None

    def leave(self, socketId: str):
        """The socket is gone."""
        with self._lock:
            left = self._joined.pop(socketId, None)
            if left is not None:
                self._markIfEmpty(left)

    def of(self, socketId: str) -> Room | None:
        """The game the socket plays in; None before it starts or asks about one."""
        with self._lock:
            roomId = self._joined.get(socketId)
            return self._rooms.get(roomId) if roomId is not None else None

    def players(self, roomId: str) -> int:
        """How many sockets play in the room."""
        with self._lock:
            return sum(1 for joined in self._joined.values() if joined == roomId)

    def __len__(self) -> int:
        """How many rooms are open."""
        with self._lock:
            return len(self._rooms)

    def _markIfEmpty(self, roomId: str):
        """Start the room's grace period if nobody is in it (the caller holds the lock)."""
        if roomId in self._rooms and roomId not in self._joined.values():
            self._emptySince.setdefault(roomId, self._clock())

    def _closeAbandoned(self):
        """Close the rooms nobody has been in for the grace period (the caller holds the lock)."""
        now = self._clock()
        for roomId in [r for r, since in self._emptySince.items() if now - since >= self._grace]:
            del self._emptySince[roomId]
            self._rooms.pop(roomId, None)
