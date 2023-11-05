import logging
from pymitter import EventEmitter
from commands.Command import Command
from commands.GameCommands import BootstrapHell
from commands.PoliceCommands import PoliceActor
from components.graph.GraphFacade import GraphFacade
from components.graph.JackGraph import JackLocation
from components.track.ActiveActorTracker import Actor
from components.track.TrackingFacade import TrackingFacade
from events.GameEvent import ActorType
from events.JackEvent import JackKilled, JackPlaced
from events.LevelEvent import AlleyMovesIdentified, CoachMovesIdentified, MoveTrackSet
from events.PoliceEvent import PolicePlaced
from fsm.EscapeTheNight import EscapeTheNight
from fsm.FSM import FSM
from fsm.LevelConfig import LevelConfig
import random

from fsm.State import State


class Hell(State):
    def __init__(
        self,
        ee: EventEmitter,
        trackingFacade: TrackingFacade,
        graphFacade: GraphFacade,
        levelConfig: LevelConfig,
    ):
        super(Hell, self).__init__(ee, trackingFacade, graphFacade)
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
        possibleSpots = self.graphFacade.getMarkedSpots_red()
        # except if it has a prior kill
        if self.levelConfig.priorKillLocations:
            possibleSpots = [
                s for s in possibleSpots if s not in self.levelConfig.priorKillLocations
            ]
        loc: JackLocation = random.choice(possibleSpots)

        self.ee.emit(JackPlaced.id, JackPlaced(loc))
        self.ee.emit(JackKilled.id, JackKilled(loc))

    def police_alarmWhistle(self):
        # place police, optionally from priors
        yellowSpots = self.graphFacade.getMarkedSpots_yellow()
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
        return self.processCmd(BootstrapHell(), self.trackingFacade.getActiveActor())
        # for simplicity we automate few commands to place police and jack

    def processCmd(self, cmd: Command, actor: Actor):
        if isinstance(cmd, BootstrapHell):
            self.jack_prepareTheScene()
            self.jack_targetsAreIdentified()
            self.police_patrollingTheStreets()
            self.jack_victimesAreChosen()
            self.jack_bloodOnTheStreets()
            self.jack_corpseOnSideWalk()
            self.police_alarmWhistle()
            return EscapeTheNight(
                self.ee,
                self.trackingFacade,
                self.graphFacade,
                self.levelConfig,
            )
        else:
            super().processCmd(cmd, actor)
