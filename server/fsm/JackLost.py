import logging
from pymitter import EventEmitter
from fsm.FSM import FSM


class JackLost(FSM):
    def __init__(self, ee: EventEmitter):
        super(JackLost, self).__init__(ee)

    def onEntry(self):
        logging.info("Jack Lost")
