"""Sessions played on by their policy seats, as the tests let them."""

from whitechapel.env.commands.command import Command
from whitechapel.play.session import Session

MOVES_AT_MOST = 10_000  # more than any game lasts: a bound, so a stuck test ends


def advance(session: Session, limit: int = MOVES_AT_MOST) -> list[Command]:
    """Let the policy seats move until someone else must act or the game ends,
    `limit` moves at most; the moves they made."""
    played = []
    while len(played) < limit:
        command = session.step()
        if command is None:
            break
        played.append(command)
    return played
