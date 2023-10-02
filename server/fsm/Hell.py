import logging
from pymitter import EventEmitter
from commands.GameCommands import DummyHell
from commands.JackCommands import JackLocation
from commands.PoliceCommands import PoliceActor, PoliceLocation
from events.JackEvent import JackPlaced
from events.LevelEvent import AlleyMovesIdentified, CoachMovesIdentified, MoveTrackSet
from events.PoliceEvent import PolicePlaced
from fsm.EscapeTheNight import EscapeTheNight
from fsm.GameFSM import FSM, LevelConfig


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
        self.processCmd(DummyHell())
        # for simplicity we automate few commands to place police and jack

    def processCmd(self, cmd: DummyHell):
        match cmd:
            case DummyHell():
                self.jack_prepareTheScene()
                self.jack_targetsAreIdentified()
                self.police_patrollingTheStreets()
                self.jack_victimesAreChosen()
                self.jack_bloodOnTheStreets()
                self.jack_corpseOnSideWalk()
                self.police_alarmWhistle()
                return EscapeTheNight(self.ee, self.levelConfig)
            case _:
                super().processCmd(cmd)
