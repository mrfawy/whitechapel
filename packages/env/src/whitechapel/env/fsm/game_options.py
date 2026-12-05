from dataclasses import dataclass


@dataclass(frozen=True)
class GameOptions:
    """How a game is driven (doc/rl-review.md R12). The defaults are the
    simulation used for training: a random setup and a Jack the engine moves.

    setupEntered: each night waits for a `NightSetup` command (the officers'
    crossings, the murder spot(s), the Time of the Crime, and on night 1 Jack's
    hideout) instead of drawing it at random: a physical board's setup, mirrored.
    jackReported: Jack is played outside the engine and his position is unknown.
    His turn takes a reported move kind (`ReportJackMove`, `ReportJackEscape`,
    `ReportJackStuck`), and searches and arrests take their result from the
    command (`PoliceSearch.clue`, `PoliceArrest.arrested`). Needs setupEntered.
    """

    setupEntered: bool = False
    jackReported: bool = False
