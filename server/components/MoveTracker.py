from pymitter import EventEmitter


class MoveTracker:
    def __init__(self, ee: EventEmitter):
        super(MoveTracker, self).__init__()
        self.currentNight = 1
        self.maxNights = 15
        self.ee = ee

    def getSpace(self):
        return [1, 2, 3, 4]
