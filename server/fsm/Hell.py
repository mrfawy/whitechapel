import logging
from pymitter import EventEmitter
from commands.GameCommands import DummyHell
from commands.PoliceCommands import PoliceActor, PoliceLocation
from components.ActiveActorTracker import ActiveActorTracker
from components.JackTracker import JackTracker
from components.PoliceTracker import PoliceTracker
from components.graph.JackGraph import JackGraph, JackLocation
from components.graph.PoliceGraph import PoliceGraph
from events.GameEvent import ActorType
from events.JackEvent import JackPlaced
from events.LevelEvent import AlleyMovesIdentified, CoachMovesIdentified, MoveTrackSet
from events.PoliceEvent import PolicePlaced
from fsm.EscapeTheNight import EscapeTheNight
from fsm.FSM import FSM
from fsm.LevelConfig import LevelConfig
import random


class Hell(FSM):
    def __init__(
        self,
        ee: EventEmitter,
        levelConfig: LevelConfig,
        jackTracker: JackTracker,
        policeTracker: PoliceTracker,
        activeActorTracker: ActiveActorTracker,
    ):
        super(Hell, self).__init__(ee)
        self.jackTracker = jackTracker
        self.policeTracker = policeTracker
        self.activeActorTracker = activeActorTracker
        self.levelConfig = levelConfig  # prepare the scene

    def jack_prepareTheScene(self):
        self.ee.emit(CoachMovesIdentified.id, self.levelConfig.availableCoachMoves)
        self.ee.emit(AlleyMovesIdentified.id, self.levelConfig.availableAlleyMoves)

    def jack_targetsAreIdentified(self):
        pass

    def police_patrollingTheStreets(self):
        pass

    def jack_victimesAreChosen(self):
        # time of crime is revealed 4 is idx of I roman numeral
        self.ee.emit(MoveTrackSet.id, MoveTrackSet(idx=4))

    def jack_bloodOnTheStreets(self):
        # choose between killing and waiting
        pass

    def police_suspenseGrows(self):
        # move wrteches and announce movetime
        pass

    def jack_readyToKill(self):
        pass

    def jack_corpseOnSideWalk(self):
        # select red spot which wasn't a priorKill
        possibleSpots = self.jackTracker.gJack.getRedMarkedSpots()
        # except if it has a prior kill
        if self.levelConfig.priorKillLocations:
            possibleSpots = [
                s for s in possibleSpots if s not in self.levelConfig.priorKillLocations
            ]
        loc: JackLocation = random.choice(possibleSpots)

        self.ee.emit(JackPlaced.id, JackPlaced(loc))

    def police_alarmWhistle(self):
        # place police, optionally from priors
        yellowSpots = self.policeTracker.gPolice.getYellowMarkedSpots()
        if self.levelConfig.priorPoliceLocations:
            # select 2 from yellow + 5 old locations
            possibleSpots = (
                random.sample(yellowSpots, 2) + self.levelConfig.priorPoliceLocations
            )

        else:
            possibleSpots = yellowSpots

        selectedPoliceSpots = random.sample(possibleSpots, 5)

        events = []
        events.append(
            PolicePlaced(
                PoliceActor(actorType=ActorType.police_1), selectedPoliceSpots[0]
            )
        )

        events.append(
            PolicePlaced(
                PoliceActor(actorType=ActorType.police_2), selectedPoliceSpots[1]
            )
        )

        events.append(
            PolicePlaced(
                PoliceActor(actorType=ActorType.police_3), selectedPoliceSpots[2]
            )
        )

        events.append(
            PolicePlaced(
                PoliceActor(actorType=ActorType.police_4), selectedPoliceSpots[3]
            )
        )

        events.append(
            PolicePlaced(
                PoliceActor(actorType=ActorType.police_5), selectedPoliceSpots[4]
            )
        )
        for ev in events:
            self.ee.emit(PolicePlaced.id, ev)

    def onEntry(self):
        logging.info("HELL")
        self.processCmd(DummyHell())
        # for simplicity we automate few commands to place police and jack

    def processCmd(self, cmd: DummyHell):
        if isinstance(cmd, DummyHell):
            self.jack_prepareTheScene()
            self.jack_targetsAreIdentified()
            self.police_patrollingTheStreets()
            self.jack_victimesAreChosen()
            self.jack_bloodOnTheStreets()
            self.jack_corpseOnSideWalk()
            self.police_alarmWhistle()
            return EscapeTheNight(
                self.ee,
                self.levelConfig,
                self.jackTracker,
                self.policeTracker,
                self.activeActorTracker,
            )
        else:
            super().processCmd(cmd)
