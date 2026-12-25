"""A text's fingerprint: a few characters that change with it, to tell two
versions of a file or a setting apart (a benchmark's pool, a study's
constraints) without keeping them whole."""

import hashlib

DIGITS = 12  # of its hash: enough to tell its versions apart


def fingerprint(text: str) -> str:
    """The text's fingerprint."""
    return hashlib.sha256(text.encode()).hexdigest()[:DIGITS]
