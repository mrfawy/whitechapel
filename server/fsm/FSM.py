from typing import List, Optional
from pymitter import EventEmitter
from commands.Command import Command
from components.graph.GraphFacade import GraphFacade
from components.track.ActiveActorTracker import Actor
from components.track.TrackingFacade import TrackingFacade
from fsm.State import State


class FSM(State):
    def __init__(
        self, ee: EventEmitter, trackingFacade: TrackingFacade, graphFacade: GraphFacade
    ):
        super(FSM, self).__init__(ee, trackingFacade, graphFacade)
        self.ee = ee
        self.currentState: State = None

    def isEndState(self, s) -> bool:
        raise NotImplementedError

    def switchToState(self, s: State):
        # once we reach an end state, no more transitions
        if not self.isEndState(self.currentState):
            if self.currentState:
                self.currentState.onExit()
            self.currentState = s
            next = self.currentState.onEntry()
            # allow  a state automatically switche to another upon entry
            if next:
                self.switchToState(next)

    def processCmd(self, cmd: Command, actor: Actor):
        if not self.currentState:
            return super().processCmd(cmd, actor)

        s = self.currentState.processCmd(cmd, actor)
        if s:
            self.switchToState(s)

    def getAvailableCommands(self, actor: Actor) -> List[Command]:
        if self.currentState:
            return self.currentState.getAvailableCommands(actor)
        return []
