from enum import Enum


class Milestone(str, Enum):
    """A milestone a league passes once, saved as its Flag's key (never change a value)."""

    bootstrapped = "bootstrapped"  # its pools are in and every pair has met
