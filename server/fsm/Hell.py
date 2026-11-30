import logging
import random
from typing import List, Optional

from pymitter import EventEmitter

import fsm.HuntingTheMonster as hm
from commands.Command import Command
from commands.GameCommands import BootstrapHell, NightSetup
from commands.PoliceCommands import PoliceActor
from components.graph.GraphFacade import GraphFacade
from components.graph.JackLocation import JackLocation
from components.graph.PoliceLocation import PoliceLocation
from components.track.Actor import Actor
from components.track.TrackingFacade import TrackingFacade
from events.GameEvent import ActorType
from events.JackEvent import JackKilled, JackPlaced, JackSelectedHideout, MoveAdvanced
from events.LevelEvent import AlleyMovesIdentified, CoachMovesIdentified, MoveTrackSet
from events.PoliceEvent import PolicePlaced
from fsm.EscapeTheNight import EscapeTheNight
from fsm.LevelConfig import LevelConfig
from fsm.State import State

OFFICERS = [ActorType.police_1, ActorType.police_2, ActorType.police_3, ActorType.police_4, ActorType.police_5]


class Hell(State):
    """A night's setup: the tokens, the Time of the Crime, the murder(s) and the
    officers' crossings (rulebook pp. 10-12, 21).

    For training it's drawn at random (G5, G7). With an entered setup
    (`LevelConfig.setupEntered`, a physical board mirrored) the state waits for a
    `NightSetup` command, checked against the same rules (`setupErrors`). Both
    end in `apply`, which emits the setup's events in the same order.
    """

    def __init__(
        self,
        ee: EventEmitter,
        trackingFacade: TrackingFacade,
        graphFacade: GraphFacade,
        levelConfig: LevelConfig,
    ):
        super(Hell, self).__init__(ee, trackingFacade, graphFacade)
        self.id = "Hell"
        self.levelConfig = levelConfig

    def onEntry(self):
        logging.info("HELL")
        if self.levelConfig.setupEntered:
            return None  # wait for the night's NightSetup
        return self.processCmd(BootstrapHell(), self.trackingFacade.getActiveActor())

    def getAvailableCommands(self, actor: Actor) -> List[Command]:
        return []  # an entered setup is one NightSetup, checked by setupErrors

    def processCmd(self, cmd: Command, actor: Actor):
        if isinstance(cmd, BootstrapHell):
            return self.apply(self.randomSetup())
        if isinstance(cmd, NightSetup):
            errors = self.setupErrors(cmd)
            if errors:
                logging.warning(f"illegal setup: {'; '.join(errors)}")
                return None
            return self.apply(cmd)
        return super().processCmd(cmd, actor)

    # ---------- what the rules allow ----------

    def priorPolice(self) -> List[PoliceLocation]:
        """Where the officers ended last night; none on night 1."""
        return list(self.levelConfig.priorPoliceLocations or [])

    def murderSpots(self) -> List[JackLocation]:
        """Red spots without a prior murder."""
        prior = self.levelConfig.priorKillLocations or []
        return [s for s in self.graphFacade.getMarkedSpots_red() if s not in prior]

    def murderCount(self) -> int:
        return 2 if self.levelConfig.doubleEvent else 1

    def policeCrossings(self) -> List[PoliceLocation]:
        """Where officers may start: the yellow crossings on night 1; later, the five
        positions from the end of the previous night plus yellow crossings not
        occupied then, at most two of them (rulebook p. 11, G7)."""
        yellow, prior = self.graphFacade.getMarkedSpots_yellow(), self.priorPolice()
        if not prior:
            return yellow
        return prior + [y for y in yellow if y not in prior]

    def needsHideout(self) -> bool:
        return self.trackingFacade.getNight() == 0 and not self.levelConfig.jackReported

    def setupErrors(self, setup: NightSetup) -> List[str]:
        """Why an entered setup breaks the rules (empty: it's legal)."""
        errors = []
        allowed = self.policeCrossings()
        if len(setup.police) != 5 or len(set(c.id for c in setup.police)) != 5:
            errors.append("five officers, each on a different crossing")
        if any(c not in allowed for c in setup.police):
            errors.append("an officer starts on a crossing the rules don't allow tonight")
        prior = self.priorPolice()
        if prior:
            if sum(1 for c in setup.police if c not in prior) > 2:
                errors.append("at most two officers start away from last night's crossings")
        spots = self.murderSpots()
        if len(setup.murders) != self.murderCount() or len(set(s.id for s in setup.murders)) != len(setup.murders):
            errors.append(f"{self.murderCount()} murder spot(s) tonight")
        if any(s not in spots for s in setup.murders):
            errors.append("a murder spot must be a red spot without a prior murder")
        if setup.timeOfCrime not in (1, 2, 3, 4, 5):
            errors.append("the Time of the Crime is I to V (1 to 5)")
        if self.needsHideout():
            if setup.hideout is None or setup.hideout not in self.graphFacade.getPossibleHideouts():
                errors.append("Jack's hideout, on one of the possible hideout spots")
        elif setup.hideout is not None:
            errors.append("the hideout is chosen once, on night 1, and only for a Jack the engine knows")
        return errors

    # ---------- the random setup (training) ----------

    def randomSetup(self) -> NightSetup:
        """The setup drawn at random, in the order the draws were always made, so
        seeded games stay the same (the hideout is drawn earlier, in Level1State)."""
        # Time of the Crime (G5): I to V with the configured weights
        timeOfCrime = random.choices([1, 2, 3, 4, 5], weights=self.levelConfig.timeOfCrimeWeights)[0]
        spots = self.murderSpots()
        if self.levelConfig.doubleEvent:
            murders = random.sample(spots, 2)
        else:
            murders = [random.choice(spots)]
        prior = self.priorPolice()
        if not prior:
            candidates = self.graphFacade.getMarkedSpots_yellow()
        else:
            free = [y for y in self.graphFacade.getMarkedSpots_yellow() if y not in prior]
            candidates = random.sample(free, 2) + prior
        police = random.sample(candidates, 5)
        return NightSetup(police=police, murders=murders, timeOfCrime=timeOfCrime)

    # ---------- applying a setup ----------

    def apply(self, setup: NightSetup) -> Optional[State]:
        self.ee.emit(CoachMovesIdentified.id, CoachMovesIdentified(self.levelConfig.availableCoachMoves))
        self.ee.emit(AlleyMovesIdentified.id, AlleyMovesIdentified(self.levelConfig.availableAlleyMoves))
        if setup.hideout is not None:
            self.ee.emit(JackSelectedHideout.id, JackSelectedHideout(at=setup.hideout))
        # move-track indices: V=0, IV=1, III=2, II=3, I=4, then squares 1..15 = 5..19
        self.ee.emit(MoveTrackSet.id, MoveTrackSet(idx=5 - setup.timeOfCrime))
        first = setup.murders[0]
        self.ee.emit(JackPlaced.id, JackPlaced(first))
        self.ee.emit(JackKilled.id, JackKilled(first))
        if self.levelConfig.doubleEvent:
            # Night 3, the double event (rulebook p. 21): two murders in consecutive
            # cells of the move track. Jack escapes from the second; going there uses
            # up his first move. The police see both crime scenes, not their order.
            self.ee.emit(JackKilled.id, JackKilled(setup.murders[1]))
            self.ee.emit(MoveAdvanced.id, MoveAdvanced())
        for officer, crossing in zip(OFFICERS, setup.police):
            self.ee.emit(PolicePlaced.id, PolicePlaced(PoliceActor(actorType=officer), crossing))
        if self.levelConfig.doubleEvent:  # the detectives act first tonight
            return hm.HuntingTheMonster(self.ee, self.trackingFacade, self.graphFacade, self.levelConfig)
        return EscapeTheNight(self.ee, self.trackingFacade, self.graphFacade, self.levelConfig)
