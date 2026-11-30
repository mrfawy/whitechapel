from enum import Enum


class Role(str, Enum):
    """A trained network's job in the league (doc/rl-review.md R6.3).

    main: the side's lineage, continued every generation, trained against a mix
    of the whole population; its snapshots are what gets deployed.
    exploiter: trained only against the other side's current main, to find and
    punish its weaknesses (a stand-in for an adaptive human); restarted from
    scratch now and then."""

    main = "main"
    exploiter = "exploiter"
