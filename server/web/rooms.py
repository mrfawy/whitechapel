import threading

from web.room import Room


class Rooms:
    """The web server's games, one per room, and the room each socket plays in
    (the socket events name no room: a socket's room is the one it last started
    or asked about). Safe to use from many threads."""

    def __init__(self):
        self._lock = threading.Lock()  # guards the two maps; each game has its room's lock
        self._rooms: dict[str, Room] = {}
        self._joined: dict[str, str] = {}  # socket id -> room id

    def newGame(self, roomId: str) -> Room:
        """A new game in the room (its old one, if any, is dropped)."""
        with self._lock:
            room = self._rooms.get(roomId)
            if room is None:
                room = self._rooms[roomId] = Room(roomId)  # with a new game
                return room
        room.newGame()
        return room

    def find(self, roomId: str) -> Room | None:
        """The room's game; None if nobody started one there."""
        with self._lock:
            return self._rooms.get(roomId)

    def join(self, socketId: str, roomId: str) -> str | None:
        """The socket plays in this room from now on; returns the room it left, if another."""
        with self._lock:
            left = self._joined.get(socketId)
            self._joined[socketId] = roomId
        return left if left != roomId else None

    def leave(self, socketId: str):
        """The socket is gone."""
        with self._lock:
            self._joined.pop(socketId, None)

    def of(self, socketId: str) -> Room | None:
        """The game the socket plays in; None before it starts or asks about one."""
        with self._lock:
            roomId = self._joined.get(socketId)
            return self._rooms.get(roomId) if roomId is not None else None
