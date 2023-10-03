from pymitter import EventEmitter


class State:
    def __init__(self, ee: EventEmitter):
        self.ee = ee

    def processCmd(self, cmd):
        raise ValueError(f"unsuppported cmd:{cmd}")

    def onEntry(self):
        pass

    def onExit(self):
        pass
