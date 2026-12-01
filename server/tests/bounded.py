"""Loops in tests that can't hang: a regression that would loop forever fails instead."""

from collections.abc import Iterator

import pytest


def steps(limit: int = 200) -> Iterator[int]:
    """Iterate at most `limit` times; a loop that hasn't broken out by then fails the test.

    for _ in steps():
        if done():
            break
        ...
    """
    yield from range(limit)
    pytest.fail(f"the loop didn't finish within {limit} steps")
