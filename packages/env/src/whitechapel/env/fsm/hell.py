import logging
import random
from collections.abc import Sequence

from pymitter import EventEmitter

from whitechapel.env.commands.command import Command
from whitechapel.env.commands.game_commands import NightSetup
from whitechapel.env.components.graph.graph_facade import GraphFacade
from whitechapel.env.components.graph.jack_location import JackLocation
from whitechapel.env.components.graph.police_location import PoliceLocation
from whitechapel.env.components.track.actor import Actor
from whitechapel.env.components.track.actor_type import OFFICERS
from whitechapel.env.components.track.move_track import TIMES_OF_CRIME, startIndex
from whitechapel.env.components.track.nights import FIRST_NIGHT, NEW_CROSSINGS_PER_NIGHT
from whitechapel.env.components.track.tracking_facade import TrackingFacade
from whitechapel.env.events.emit import emit
from whitechapel.env.events.jack_events import JackKilled, JackPlaced, JackSelectedHideout, MoveAdvanced
from whitechapel.env.events.night_events import AlleyMovesIdentified, CoachMovesIdentified, MoveTrackSet
from whitechapel.env.events.police_events import PolicePlaced
from whitechapel.env.fsm.illegal_command_error import IllegalCommandError
from whitechapel.env.fsm.night import Night
from whitechapel.env.fsm.night_phase import NightPhase
from whitechapel.env.fsm.transition import Transition
from whitechapel.env.fsm.turn_phase import TurnPhase

log = logging.getLogger(__name__)


class Hell(NightPhase):
    """A night's setup: the tokens, the Time of the Crime, the murder(s) and the
    officers' crossings (rulebook pp. 10-12, 21).

    For training it's drawn at random from the game's own generator (rulebook pp. 6, 10-11, 13-14, 18),
    Jack's hideout included on night 1. With an entered setup
    (`GameMode.setupEntered`, a physical board mirrored) the state waits for a
    `NightSetup` command, checked against the same rules (`setupErrors`). Both
    are a `NightSetup`, and both end in `apply`, which emits its events.
    """

    def __init__(
        self,
        events: EventEmitter,
        trackingFacade: TrackingFacade,
        graphFacade: GraphFacade,
        night: Night,
        rng: random.Random,
    ):
        super().__init__(events, trackingFacade, graphFacade, night)
        self.rng = rng  # the game's draws (Game.rng): this state is the one that draws

    def onEntry(self) -> Transition | None:
        log.info("the night's setup")
        if self.night.mode.setupEntered:
            return None  # wait for the night's NightSetup
        return self.apply(self.randomSetup())

    def processCmd(self, command: Command, actor: Actor) -> Transition:
        if not isinstance(command, NightSetup):
            raise IllegalCommandError(command, [], "the night waits for its setup")
        errors = self.setupErrors(command)  # an entered setup is one NightSetup, checked against the rules
        if errors:
            raise IllegalCommandError(command, [], "; ".join(errors))
        return self.apply(command)

    def phase(self) -> TurnPhase:
        return TurnPhase.setup

    # ---------- what the rules allow ----------

    def priorPolice(self) -> list[PoliceLocation]:
        """Where the officers ended last night; none on night 1."""
        return list(self.night.priorPolice)

    def murderSpots(self) -> list[JackLocation]:
        """Red spots without a prior murder."""
        prior = self.night.priorMurders
        return [s for s in self.graphFacade.redSpots() if s not in prior]

    def murderCount(self) -> int:
        return self.night.rules.murders

    def policeCrossings(self) -> list[PoliceLocation]:
        """Where officers may start: the yellow crossings on night 1; later, the five
        positions from the end of the previous night plus yellow crossings not
        occupied then, at most two of them (rulebook p. 11)."""
        yellow, prior = self.graphFacade.yellowCrossings(), self.priorPolice()
        if not prior:
            return yellow
        return prior + [y for y in yellow if y not in prior]

    def officerCrossings(self, placed: Sequence[PoliceLocation]) -> list[PoliceLocation]:
        """The crossings the next officer may start on, given the officers placed
        so far: an allowed crossing nobody stands on, and once
        NEW_CROSSINGS_PER_NIGHT of them are off last night's crossings, only
        those (rulebook p. 11)."""
        allowed = [c for c in self.policeCrossings() if c not in placed]
        prior = self.priorPolice()
        if prior and self._newCrossings(placed) >= NEW_CROSSINGS_PER_NIGHT:
            return [c for c in allowed if c in prior]
        return allowed

    def needsHideout(self) -> bool:
        return self.night.number == FIRST_NIGHT and not self.night.mode.jackReported

    def hideouts(self) -> list[JackLocation]:
        """The spots Jack may choose his hideout from (when the setup needs it)."""
        return self.graphFacade.possibleHideouts()

    def setupErrors(self, setup: NightSetup) -> list[str]:
        """Why an entered setup breaks the rules (rulebook p. 11; empty: it's legal)."""
        return [
            *self.officerErrors(setup.police),
            *self.murderErrors(setup.murders),
            *self.timeOfCrimeErrors(setup.timeOfCrime),
            *self.hideoutErrors(setup.hideout),
        ]

    def officerErrors(self, police: tuple[PoliceLocation, ...]) -> list[str]:
        """Every officer on a crossing of their own, each allowed tonight, at most
        NEW_CROSSINGS_PER_NIGHT of them off last night's crossings."""
        errors = []
        if len(police) != len(OFFICERS) or len({c.id for c in police}) != len(OFFICERS):
            errors.append("five officers, each on a different crossing")
        allowed = self.policeCrossings()
        if any(c not in allowed for c in police):
            errors.append("an officer starts on a crossing the rules don't allow tonight")
        prior = self.priorPolice()
        if prior and self._newCrossings(police) > NEW_CROSSINGS_PER_NIGHT:
            errors.append("at most two officers start away from last night's crossings")
        return errors

    def _newCrossings(self, police: Sequence[PoliceLocation]) -> int:
        """How many of these officers start off last night's crossings."""
        prior = self.priorPolice()
        return sum(1 for c in police if c not in prior)

    def murderErrors(self, murders: tuple[JackLocation, ...]) -> list[str]:
        """Tonight's murders, each on a red spot with no prior murder."""
        errors = []
        if len(murders) != self.murderCount() or len({s.id for s in murders}) != len(murders):
            errors.append(f"{self.murderCount()} murder spot(s) tonight")
        spots = self.murderSpots()
        if any(s not in spots for s in murders):
            errors.append("a murder spot must be a red spot without a prior murder")
        return errors

    def timeOfCrimeErrors(self, timeOfCrime: int) -> list[str]:
        if timeOfCrime not in TIMES_OF_CRIME:
            return ["the Time of the Crime is I to V (1 to 5)"]
        return []

    def hideoutErrors(self, hideout: JackLocation | None) -> list[str]:
        """Jack's hideout, chosen on the first night only, by a Jack the engine knows."""
        if not self.needsHideout():
            return (
                []
                if hideout is None
                else ["the hideout is chosen once, on night 1, and only for a Jack the engine knows"]
            )
        if hideout is None or hideout not in self.hideouts():
            return ["Jack's hideout, on one of the possible hideout spots"]
        return []

    # ---------- the random setup (training) ----------

    def randomSetup(self) -> NightSetup:
        """The setup drawn from the game's generator: the hideout (on night 1), the
        Time of the Crime, the murders, then the officers, in that order, so a
        seeded game always draws the same."""
        hideout = self.rng.choice(self.hideouts()) if self.needsHideout() else None
        # Time of the Crime (rulebook pp. 6, 13-14, 18): I to V with the configured weights
        timeOfCrime = self.rng.choices(TIMES_OF_CRIME, weights=self.night.timeOfCrimeWeights)[0]
        spots = self.murderSpots()
        murders = (
            self.rng.sample(spots, self.murderCount()) if self.night.rules.doubleEvent else [self.rng.choice(spots)]
        )
        prior = self.priorPolice()
        if not prior:
            candidates = self.graphFacade.yellowCrossings()
        else:
            free = [y for y in self.graphFacade.yellowCrossings() if y not in prior]
            candidates = self.rng.sample(free, NEW_CROSSINGS_PER_NIGHT) + prior
        police = self.rng.sample(candidates, len(OFFICERS))
        return NightSetup(police=tuple(police), murders=tuple(murders), timeOfCrime=timeOfCrime, hideout=hideout)

    # ---------- applying a setup ----------

    def apply(self, setup: NightSetup) -> Transition:
        emit(self.events, CoachMovesIdentified(self.night.rules.coachMoves))
        emit(self.events, AlleyMovesIdentified(self.night.rules.alleyMoves))
        if setup.hideout is not None:
            emit(self.events, JackSelectedHideout(at=setup.hideout))
        emit(self.events, MoveTrackSet(idx=startIndex(setup.timeOfCrime)))
        first = setup.murders[0]
        emit(self.events, JackPlaced(first))
        emit(self.events, JackKilled(first))
        if self.night.rules.doubleEvent:
            # Night 3, the double event (rulebook p. 21): two murders in consecutive
            # cells of the move track. Jack escapes from the second; going there uses
            # up his first move. The police see both crime scenes, not their order.
            emit(self.events, JackKilled(setup.murders[1]))
            emit(self.events, MoveAdvanced())
        for officer, crossing in zip(OFFICERS, setup.police, strict=False):
            emit(self.events, PolicePlaced(Actor(actorType=officer), crossing))
        if self.night.rules.doubleEvent:  # the detectives act first tonight
            return Transition.huntingTheMonster
        return Transition.escapeTheNight
