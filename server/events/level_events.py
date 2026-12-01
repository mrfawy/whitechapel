from events.game_events import Event


class CoachMovesIdentified(Event):
    id = "game.level.coach.identify"

    def __init__(self, count: int):
        super().__init__()
        self.count = count


class AlleyMovesIdentified(Event):
    id = "game.level.alley.identify"

    def __init__(self, count: int):
        super().__init__()
        self.count = count


class MoveTrackSet(Event):
    id = "game.level.move.set"

    def __init__(self, idx: int):
        super().__init__()
        self.idx = idx
