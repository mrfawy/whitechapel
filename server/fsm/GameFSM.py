from pymitter import EventEmitter
import logging
from commands.JackCommands import JackLocation
from commands.PoliceCommands import PoliceActor, PoliceLocation
from events.GameEvent import GameEvent

from pydantic import BaseModel
from typing import List, Optional

from events.JackEvent import JackPlaced
from events.LevelEvent import AlleyMovesIdentified, CoachMovesIdentified, MoveTrackSet
from events.PoliceEvent import PolicePlaced


class State:
    def __init__(self, ee: EventEmitter):
        self.ee = ee

    def processCmd(self, cmd):
        pass

    def onEntry(self):
        pass

    def onExit(self):
        pass


class FSM(State):
    def __init__(self, ee: EventEmitter):
        super(FSM, self).__init__(ee)
        self.ee = ee
        self.currentState: State = None

    def switchToState(self, s: State):
        if self.currentState:
            self.currentState.onExit()
        self.currentState = s
        self.currentState.onEntry()

    def processCmd(self, cmd):
        s = self.currentState.processCmd(cmd)
        if s:
            self.switchToState(s)


class Level2State(State):
    def __init__(self, ee: EventEmitter):
        super(Level2State, self).__init__(ee)

    def onEntry(self):
        return logging.info("enter level1")


class GameEndState(State):
    def __init__(self, ee: EventEmitter, jackWon: bool):
        super(GameEndState, self).__init__(ee)
        self.jackWon = jackWon

    def onEntry(self):
        return logging.info(f"game end:jackWon{self.jackWon}")


class LevelConfig(BaseModel):
    priorPoliceLocations: Optional[List] = None
    priorKillLocations: Optional[List] = None
    availableCoachMoves: int
    availableAlleyMoves: int


class Hell(FSM):
    def __init__(self, ee: EventEmitter, levelConfig: LevelConfig):
        super(Hell, self).__init__(ee)
        self.levelConfig = levelConfig  # prepare the scene

    def jack_prepareTheScene(self):
        self.ee.emit(CoachMovesIdentified.id, self.levelConfig.availableCoachMoves)
        self.ee.emit(AlleyMovesIdentified.id, self.levelConfig.availableAlleyMoves)

    def jack_targetsAreIdentified(self):
        pass

    def police_patrollingTheStreets(self):
        pass

    def jack_victimesAreChosen(self):
        # time of crime is revealed
        self.ee.emit(MoveTrackSet.id, 1)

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
        loc: JackLocation = None
        self.ee.emit(JackPlaced.id, JackPlaced(loc))

    def police_alarmWhistle(self):
        # place police, optionally from priors
        # todo: repeat for 5 agents
        loc: PoliceLocation = None
        actor: PoliceActor = None
        ev = PolicePlaced(actor, loc)
        self.ee.emit(PolicePlaced.id, ev)

    def onEntry(self):
        logging.info("HELL")
        # for simplicity we automate few commands to place police and jack
        self.jack_prepareTheScene()
        self.jack_targetsAreIdentified()
        self.police_patrollingTheStreets()
        self.jack_victimesAreChosen()
        self.jack_bloodOnTheStreets()
        self.jack_corpseOnSideWalk()
        self.police_alarmWhistle()

    def processCmd(self, cmd):
        return GameEndState(self.ee, jackWon=True)


class Level1State(FSM):
    def __init__(self, ee: EventEmitter):
        super(Level1State, self).__init__(ee)
        self.initialLevelConfig = LevelConfig(
            availableCoachMoves=3, availableAlleyMoves=2
        )

    def onEntry(self):
        logging.info("enter level1")
        self.switchToState(Hell(self.ee, self.initialLevelConfig))


class GameFSM(FSM):
    def __init__(self, ee: EventEmitter):
        super(GameFSM, self).__init__(ee)
        self.ee.on(GameEvent.start, self.onGameStart)

    def onGameStart(self, args):
        logging.info(f"hey game")
        self.switchToState(Level1State(self.ee))
