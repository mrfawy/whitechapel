from datetime import UTC, datetime


def utcNow() -> datetime:
    """Now, in UTC, without the zone: sqlite keeps no zone, so every time the
    store writes is UTC and compares with what it reads back."""
    return datetime.now(UTC).replace(tzinfo=None)
