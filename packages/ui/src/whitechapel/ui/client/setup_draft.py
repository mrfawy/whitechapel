from whitechapel.env.commands.game_commands import NightSetup
from whitechapel.env.components.graph.jack_location import JackLocation
from whitechapel.env.components.graph.police_location import PoliceLocation
from whitechapel.env.fsm.hell import Hell
from whitechapel.ui.client.setup_step import SetupStep


class SetupDraft:
    """A night's setup as it's being clicked in at the client, mirroring the
    physical board: the five officers in order, the murder spot(s), Jack's
    hideout (night 1, when the engine knows Jack), then the Time of the Crime.
    Only what the rules allow is offered (`candidates`), and `undo` takes back
    the last choice."""

    def __init__(self, rules: Hell):
        self.rules = rules
        self.officers: list[PoliceLocation] = []
        self.murders: list[JackLocation] = []
        self.hideout: JackLocation | None = None
        self.timeOfCrime: int | None = None
        self.history: list[SetupStep] = []  # which step each choice was for, for undo

    @property
    def step(self) -> SetupStep:
        if len(self.officers) < 5:
            return SetupStep.officers
        if len(self.murders) < self.rules.murderCount():
            return SetupStep.murders
        if self.rules.needsHideout() and self.hideout is None:
            return SetupStep.hideout
        if self.timeOfCrime is None:
            return SetupStep.time
        return SetupStep.confirm

    def prompt(self) -> str:
        step = self.step
        if step == SetupStep.officers:
            return f"Click officer {len(self.officers) + 1}'s crossing"
        if step == SetupStep.murders:
            n = self.rules.murderCount()
            return "Click the murder spot" if n == 1 else f"Click murder spot {len(self.murders) + 1} of {n}"
        if step == SetupStep.hideout:
            return "Click Jack's hideout (only you see it)"
        if step == SetupStep.time:
            return "Pick the Time of the Crime"
        return "Confirm the setup"

    @property
    def picksTime(self) -> bool:
        """Whether the Time of the Crime can be picked (or changed) now."""
        return self.step in (SetupStep.time, SetupStep.confirm)

    def candidates(self) -> list[PoliceLocation] | list[JackLocation]:
        """The board locations the current step can take."""
        step = self.step
        if step == SetupStep.officers:
            allowed = [c for c in self.rules.policeCrossings() if c not in self.officers]
            prior = self.rules.priorPolice()
            if prior and sum(1 for c in self.officers if c not in prior) >= 2:  # G7: at most two new
                allowed = [c for c in allowed if c in prior]
            return allowed
        if step == SetupStep.murders:
            return [s for s in self.rules.murderSpots() if s not in self.murders]
        if step == SetupStep.hideout:
            return self.rules.hideouts()
        return []

    def pick(self, loc: PoliceLocation | JackLocation) -> bool:
        """Take a clicked location for the current step; False if it can't take it."""
        if loc not in self.candidates():
            return False
        step = self.step
        if isinstance(loc, PoliceLocation):  # the officers' step: they stand on crossings
            self.officers.append(loc)
        elif step == SetupStep.murders:
            self.murders.append(loc)
        else:
            self.hideout = loc
        self.history.append(step)
        return True

    def setTime(self, timeOfCrime: int):
        if self.picksTime:
            if self.timeOfCrime is None:
                self.history.append(SetupStep.time)
            self.timeOfCrime = timeOfCrime

    def undo(self):
        if not self.history:
            return
        step = self.history.pop()
        if step == SetupStep.officers:
            self.officers.pop()
        elif step == SetupStep.murders:
            self.murders.pop()
        elif step == SetupStep.hideout:
            self.hideout = None
        else:
            self.timeOfCrime = None

    def toSetup(self) -> NightSetup:
        if self.timeOfCrime is None:
            raise ValueError("the setup isn't complete: pick the Time of the Crime")
        return NightSetup(
            police=tuple(self.officers),
            murders=tuple(self.murders),
            timeOfCrime=self.timeOfCrime,
            hideout=self.hideout,
        )
