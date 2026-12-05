"""What a test expects to be there, typed as there: a lookup that may return None
(the active actor, Jack's location, a registry row...) fails the test instead."""

from typing import TypeVar

T = TypeVar("T")


def present(value: T | None) -> T:
    """The value; the test fails when it is None (an AssertionError, as a failed assert is)."""
    if value is None:
        raise AssertionError("expected a value, got None")
    return value
