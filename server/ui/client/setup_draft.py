from commands.game_commands import NightSetup
from fsm.hell import Hell


class SetupDraft:
    """A night's setup as it's being clicked in at the client, mirroring the
    physical board: the five officers in order, the murder spot(s), Jack's
    hideout (night 1, when the engine knows Jack), then the Time of the Crime.
    Only what the rules allow is offered (`candidates`), and `undo` takes back
    the last choice."""

    STEPS = ("officers", "murders", "hideout", "time", "confirm")

    def __init__(self, rules: Hell):
        self.rules = rules
        self.officers: list = []
        self.murders: list = []
        self.hideout = None
        self.timeOfCrime: int | None = None
        self.history: list[str] = []  # which field each choice went to, for undo

    @property
    def step(self) -> str:
        if len(self.officers) < 5:
            return "officers"
        if len(self.murders) < self.rules.murderCount():
            return "murders"
        if self.rules.needsHideout() and self.hideout is None:
            return "hideout"
        if self.timeOfCrime is None:
            return "time"
        return "confirm"

    def prompt(self) -> str:
        step = self.step
        if step == "officers":
            return f"Click officer {len(self.officers) + 1}'s crossing"
        if step == "murders":
            n = self.rules.murderCount()
            return "Click the murder spot" if n == 1 else f"Click murder spot {len(self.murders) + 1} of {n}"
        if step == "hideout":
            return "Click Jack's hideout (only you see it)"
        if step == "time":
            return "Pick the Time of the Crime"
        return "Confirm the setup"

    def candidates(self) -> list:
        """The board locations the current step can take."""
        step = self.step
        if step == "officers":
            allowed = [c for c in self.rules.policeCrossings() if c not in self.officers]
            prior = self.rules.priorPolice()
            if prior and sum(1 for c in self.officers if c not in prior) >= 2:  # G7: at most two new
                allowed = [c for c in allowed if c in prior]
            return allowed
        if step == "murders":
            return [s for s in self.rules.murderSpots() if s not in self.murders]
        if step == "hideout":
            return self.rules.graphFacade.getPossibleHideouts()
        return []

    def pick(self, loc) -> bool:
        """Take a clicked location for the current step; False if it can't take it."""
        if loc not in self.candidates():
            return False
        step = self.step
        if step == "officers":
            self.officers.append(loc)
        elif step == "murders":
            self.murders.append(loc)
        else:
            self.hideout = loc
        self.history.append(step)
        return True

    def setTime(self, timeOfCrime: int):
        if self.step in ("time", "confirm"):
            if self.timeOfCrime is None:
                self.history.append("time")
            self.timeOfCrime = timeOfCrime

    def undo(self):
        if not self.history:
            return
        step = self.history.pop()
        if step == "officers":
            self.officers.pop()
        elif step == "murders":
            self.murders.pop()
        elif step == "hideout":
            self.hideout = None
        else:
            self.timeOfCrime = None

    def toSetup(self) -> NightSetup:
        return NightSetup(
            police=tuple(self.officers),
            murders=tuple(self.murders),
            timeOfCrime=self.timeOfCrime,
            hideout=self.hideout,
        )
