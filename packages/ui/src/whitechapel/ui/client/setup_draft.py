from collections.abc import Callable
from functools import partial

from whitechapel.env.commands.game_commands import NightSetup
from whitechapel.env.components.graph.board_location import BoardLocation
from whitechapel.env.components.graph.jack_location import JackLocation
from whitechapel.env.components.graph.police_location import PoliceLocation
from whitechapel.env.components.track.actor_type import OFFICERS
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
        self._candidates: dict[SetupStep, Callable[[], list[PoliceLocation] | list[JackLocation]]] = {
            SetupStep.officers: lambda: rules.officerCrossings(self.officers),
            SetupStep.murders: lambda: [s for s in rules.murderSpots() if s not in self.murders],
            SetupStep.hideout: rules.hideouts,
        }
        self._undo: dict[SetupStep, Callable[[], object]] = {
            SetupStep.officers: self.officers.pop,
            SetupStep.murders: self.murders.pop,
            SetupStep.hideout: partial(setattr, self, "hideout", None),
            SetupStep.time: partial(setattr, self, "timeOfCrime", None),
        }

    @property
    def step(self) -> SetupStep:
        if len(self.officers) < len(OFFICERS):
            return SetupStep.officers
        if len(self.murders) < self.rules.murderCount():
            return SetupStep.murders
        if self.rules.needsHideout() and self.hideout is None:
            return SetupStep.hideout
        if self.timeOfCrime is None:
            return SetupStep.time
        return SetupStep.confirm

    def prompt(self) -> str:
        prompts = {
            SetupStep.officers: lambda: f"Click officer {len(self.officers) + 1}'s crossing",
            SetupStep.murders: self._murderPrompt,
            SetupStep.hideout: lambda: "Click Jack's hideout (only you see it)",
            SetupStep.time: lambda: "Pick the Time of the Crime",
            SetupStep.confirm: lambda: "Confirm the setup",
        }
        return prompts[self.step]()

    def _murderPrompt(self) -> str:
        count = self.rules.murderCount()
        return "Click the murder spot" if count == 1 else f"Click murder spot {len(self.murders) + 1} of {count}"

    @property
    def picksTime(self) -> bool:
        """Whether the Time of the Crime can be picked (or changed) now."""
        return self.step in (SetupStep.time, SetupStep.confirm)

    def candidates(self) -> list[PoliceLocation] | list[JackLocation]:
        """The board locations the current step can take."""
        candidates = self._candidates.get(self.step)
        return candidates() if candidates is not None else []

    def pick(self, loc: BoardLocation) -> bool:
        """Take a clicked location for the current step; False if it can't take it."""
        if loc not in self.candidates():
            return False
        step = self.step
        if isinstance(loc, PoliceLocation):  # the officers' step: they stand on crossings
            self.officers.append(loc)
        elif isinstance(loc, JackLocation) and step == SetupStep.murders:
            self.murders.append(loc)
        elif isinstance(loc, JackLocation):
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
        self._undo[self.history.pop()]()

    def toSetup(self) -> NightSetup:
        if self.timeOfCrime is None:
            raise ValueError("the setup isn't complete: pick the Time of the Crime")
        return NightSetup(
            police=tuple(self.officers),
            murders=tuple(self.murders),
            timeOfCrime=self.timeOfCrime,
            hideout=self.hideout,
        )
