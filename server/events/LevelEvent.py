class CoachMovesIdentified:
    id = "game.level.coach.identify"

    def __init__(self, count: int):
        super(CoachMovesIdentified, self).__init__()
        self.count = count


class AlleyMovesIdentified:
    id = "game.level.alley.identify"

    def __init__(self, count: int):
        super(AlleyMovesIdentified, self).__init__()
        self.count = count


class MoveTrackSet:
    id = "game.level.move.set"

    def __init__(self, position: int):
        super(MoveTrackSet, self).__init__()
        self.position = position


class MoveTrackAdvance:
    id = "game.level.move.advance"

    def __init__(self, count: int):
        super(MoveTrackAdvance, self).__init__()
        self.count = count
