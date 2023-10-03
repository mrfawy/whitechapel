from events.GameEvent import Event


class CoachMovesIdentified(Event):
    id = "game.level.coach.identify"

    def __init__(self, count: int):
        super(CoachMovesIdentified, self).__init__(id)
        self.count = count


class AlleyMovesIdentified(Event):
    id = "game.level.alley.identify"

    def __init__(self, count: int):
        super(AlleyMovesIdentified, self).__init__(id)
        self.count = count


class MoveTrackSet(Event):
    id = "game.level.move.set"

    def __init__(self, position: int):
        super(MoveTrackSet, self).__init__(id)
        self.position = position


class MoveTrackAdvance(Event):
    id = "game.level.move.advance"

    def __init__(self, count: int):
        super(MoveTrackAdvance, self).__init__(id)
        self.count = count
