import logging
import random

from pymitter import EventEmitter

from whitechapel.env.commands.command import Command
from whitechapel.env.commands.game_commands import NightSetup
from whitechapel.env.components.graph.graph_facade import GraphFacade
from whitechapel.env.components.graph.jack_location import JackLocation
from whitechapel.env.components.graph.police_location import PoliceLocation
from whitechapel.env.components.track.actor import Actor
from whitechapel.env.components.track.actor_type import OFFICERS
from whitechapel.env.components.track.move_track import TIMES_OF_CRIME, startIndex
from whitechapel.env.components.track.tracking_facade import TrackingFacade
from whitechapel.env.events.emit import emit
from whitechapel.env.events.jack_events import JackKilled, JackPlaced, JackSelectedHideout, MoveAdvanced
from whitechapel.env.events.level_events import AlleyMovesIdentified, CoachMovesIdentified, MoveTrackSet
from whitechapel.env.events.police_events import PolicePlaced
from whitechapel.env.fsm.illegal_command_error import IllegalCommandError
from whitechapel.env.fsm.level_config import LevelConfig
from whitechapel.env.fsm.night_phase import NightPhase
from whitechapel.env.fsm.transition import Transition

log = logging.getLogger(__name__)


class Hell(NightPhase):
    """A night's setup: the tokens, the Time of the Crime, the murder(s) and the
    officers' crossings (rulebook pp. 10-12, 21).

    For training it's drawn at random from the game's own generator (G5, G7),
    Jack's hideout included on night 1. With an entered setup
    (`GameOptions.setupEntered`, a physical board mirrored) the state waits for a
    `NightSetup` command, checked against the same rules (`setupErrors`). Both
    are a `NightSetup`, and both end in `apply`, which emits its events.
    """

    def __init__(
        self,
        ee: EventEmitter,
        trackingFacade: TrackingFacade,
        graphFacade: GraphFacade,
        levelConfig: LevelConfig,
        rng: random.Random,
    ):
        super().__init__(ee, trackingFacade, graphFacade, levelConfig)
        self.rng = rng  # the game's draws (Game.rng): this state is the one that draws

    def onEntry(self) -> Transition | None:
        log.info("the night's setup")
        if self.levelConfig.options.setupEntered:
            return None  # wait for the night's NightSetup
        return self.apply(self.randomSetup())

    def processCmd(self, cmd: Command, actor: Actor) -> Transition:
        if not isinstance(cmd, NightSetup):
            raise IllegalCommandError(cmd, [], "the night waits for its setup")
        errors = self.setupErrors(cmd)  # an entered setup is one NightSetup, checked against the rules
        if errors:
            raise IllegalCommandError(cmd, [], "; ".join(errors))
        return self.apply(cmd)

    # ---------- what the rules allow ----------

    def priorPolice(self) -> list[PoliceLocation]:
        """Where the officers ended last night; none on night 1."""
        return list(self.levelConfig.priorPoliceLocations)

    def murderSpots(self) -> list[JackLocation]:
        """Red spots without a prior murder."""
        prior = self.levelConfig.priorKillLocations
        return [s for s in self.graphFacade.getRedSpots() if s not in prior]

    def murderCount(self) -> int:
        return 2 if self.levelConfig.doubleEvent else 1

    def policeCrossings(self) -> list[PoliceLocation]:
        """Where officers may start: the yellow crossings on night 1; later, the five
        positions from the end of the previous night plus yellow crossings not
        occupied then, at most two of them (rulebook p. 11, G7)."""
        yellow, prior = self.graphFacade.getYellowCrossings(), self.priorPolice()
        if not prior:
            return yellow
        return prior + [y for y in yellow if y not in prior]

    def needsHideout(self) -> bool:
        return self.trackingFacade.getNight() == 0 and not self.levelConfig.options.jackReported

    def hideouts(self) -> list[JackLocation]:
        """The spots Jack may choose his hideout from (when the setup needs it)."""
        return self.graphFacade.getPossibleHideouts()

    def setupErrors(self, setup: NightSetup) -> list[str]:
        """Why an entered setup breaks the rules (empty: it's legal)."""
        errors = []
        allowed = self.policeCrossings()
        if len(setup.police) != 5 or len({c.id for c in setup.police}) != 5:
            errors.append("five officers, each on a different crossing")
        if any(c not in allowed for c in setup.police):
            errors.append("an officer starts on a crossing the rules don't allow tonight")
        prior = self.priorPolice()
        if prior and sum(1 for c in setup.police if c not in prior) > 2:
            errors.append("at most two officers start away from last night's crossings")
        spots = self.murderSpots()
        if len(setup.murders) != self.murderCount() or len({s.id for s in setup.murders}) != len(setup.murders):
            errors.append(f"{self.murderCount()} murder spot(s) tonight")
        if any(s not in spots for s in setup.murders):
            errors.append("a murder spot must be a red spot without a prior murder")
        if setup.timeOfCrime not in TIMES_OF_CRIME:
            errors.append("the Time of the Crime is I to V (1 to 5)")
        if self.needsHideout():
            if setup.hideout is None or setup.hideout not in self.hideouts():
                errors.append("Jack's hideout, on one of the possible hideout spots")
        elif setup.hideout is not None:
            errors.append("the hideout is chosen once, on night 1, and only for a Jack the engine knows")
        return errors

    # ---------- the random setup (training) ----------

    def randomSetup(self) -> NightSetup:
        """The setup drawn from the game's generator: the hideout (on night 1), the
        Time of the Crime, the murders, then the officers, in that order, so a
        seeded game always draws the same."""
        hideout = self.rng.choice(self.hideouts()) if self.needsHideout() else None
        # Time of the Crime (G5): I to V with the configured weights
        timeOfCrime = self.rng.choices(TIMES_OF_CRIME, weights=self.levelConfig.timeOfCrimeWeights)[0]
        spots = self.murderSpots()
        murders = self.rng.sample(spots, 2) if self.levelConfig.doubleEvent else [self.rng.choice(spots)]
        prior = self.priorPolice()
        if not prior:
            candidates = self.graphFacade.getYellowCrossings()
        else:
            free = [y for y in self.graphFacade.getYellowCrossings() if y not in prior]
            candidates = self.rng.sample(free, 2) + prior
        police = self.rng.sample(candidates, 5)
        return NightSetup(police=tuple(police), murders=tuple(murders), timeOfCrime=timeOfCrime, hideout=hideout)

    # ---------- applying a setup ----------

    def apply(self, setup: NightSetup) -> Transition:
        emit(self.ee, CoachMovesIdentified(self.levelConfig.availableCoachMoves))
        emit(self.ee, AlleyMovesIdentified(self.levelConfig.availableAlleyMoves))
        if setup.hideout is not None:
            emit(self.ee, JackSelectedHideout(at=setup.hideout))
        emit(self.ee, MoveTrackSet(idx=startIndex(setup.timeOfCrime)))
        first = setup.murders[0]
        emit(self.ee, JackPlaced(first))
        emit(self.ee, JackKilled(first))
        if self.levelConfig.doubleEvent:
            # Night 3, the double event (rulebook p. 21): two murders in consecutive
            # cells of the move track. Jack escapes from the second; going there uses
            # up his first move. The police see both crime scenes, not their order.
            emit(self.ee, JackKilled(setup.murders[1]))
            emit(self.ee, MoveAdvanced())
        for officer, crossing in zip(OFFICERS, setup.police, strict=False):
            emit(self.ee, PolicePlaced(Actor(actorType=officer), crossing))
        if self.levelConfig.doubleEvent:  # the detectives act first tonight
            return Transition.huntingTheMonster
        return Transition.escapeTheNight
