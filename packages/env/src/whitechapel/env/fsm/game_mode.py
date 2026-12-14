from enum import Enum


class GameMode(str, Enum):
    """How a game is driven (doc/rl-review.md R12).

    simulated: the training simulation, a random setup each night and a Jack
    the engine moves.
    enteredSetup: each night waits for a `NightSetup` command (the officers'
    crossings, the murder spot(s), the Time of the Crime, and on night 1 Jack's
    hideout): a physical board's setup, mirrored. The engine still moves Jack.
    reportedJack: an entered setup, and Jack played outside the engine, his
    position unknown. His turn takes a reported move kind (`ReportJackMove`,
    `ReportJackEscape`, `ReportJackStuck`: ReportedEscapeTheNight), and searches
    and arrests take their result from the command (`PoliceSearch.clue`,
    `PoliceArrest.arrested`)."""

    simulated = "simulated"
    enteredSetup = "enteredSetup"
    reportedJack = "reportedJack"

    @property
    def setupEntered(self) -> bool:
        return self is not GameMode.simulated

    @property
    def jackReported(self) -> bool:
        return self is GameMode.reportedJack
