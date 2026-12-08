from typing import Any

Received = list[dict[str, Any]]


class SocketPlayer:
    """A socket connected to the web server (api/app.py), used as the React client
    uses it: emit an event, read what the server sent back."""

    def __init__(self, server):
        self.client = server.socketio.test_client(server.app)

    def send(self, event: str, *args) -> Received:
        """Emit the event; everything this socket received since the last call."""
        self.client.emit(event, *args)
        return self.received()

    def received(self) -> Received:
        return self.client.get_received()

    def reply(self, event: str, *args) -> Any:
        """Emit the event and return the payload of its reply (the one with the same name)."""
        replies = [r for r in self.send(event, *args) if r["name"] == event]
        assert replies, f"no {event} reply"
        return replies[-1]["args"][0]

    def toasts(self, event: str, *args) -> list[str]:
        """Emit the event and return the toasts it got."""
        return toastsIn(self.send(event, *args))

    def state(self) -> dict:
        """The game's state (the socket's room)."""
        return self.reply("gameState")

    def commands(self) -> list[dict[str, str]]:
        """The legal commands now."""
        return self.reply("commands")

    def play(self, command: dict[str, str]) -> dict:
        """Play a legal command; returns the new state."""
        received = self.send("play", command)
        assert not toastsIn(received), f"{command} refused: {toastsIn(received)}"
        states = [r["args"][0] for r in received if r["name"] == "gameState"]
        assert states, f"no state after {command}"
        return states[-1]

    def disconnect(self):
        if self.client.is_connected():
            self.client.disconnect()


def toastsIn(received: Received) -> list[str]:
    return [r["args"][0] for r in received if r["name"] == "notify/toast"]
