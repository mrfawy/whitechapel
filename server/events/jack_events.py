from components.graph.jack_location import JackLocation
from components.track.move_kind import MoveKind
from events.game_events import Event


class JackPlaced(Event):
    id = "jack.placed"

    def __init__(self, at: JackLocation):
        super().__init__()
        self.at = at


class JackKilled(Event):
    id = "jack.killed"

    def __init__(self, at: JackLocation):
        super().__init__()
        self.at = at


class JackMoved(Event):
    id = "jack.moved"

    def __init__(self, to: JackLocation, kind: MoveKind = MoveKind.normal):
        super().__init__()
        self.to = to
        self.kind = kind


class JackSelectedHideout(Event):
    id = "jack.hideout.selected"

    def __init__(self, at: JackLocation):
        super().__init__()
        self.at = at


class JackArrivedHideout(Event):
    """Jack declared his escape on his hideout; the night ends (G6). Public."""

    id = "jack.hideout.arrived"

    def __init__(self, at: JackLocation):
        super().__init__()
        self.at = at


class JackHasNoValidMoves(Event):
    id = "jack.nomoves"

    def __init__(self):
        super().__init__()


class JackArrested(Event):
    id = "game.end.jacklost"

    def __init__(self):
        super().__init__()


class MoveAdvanced(Event):
    id = "game.move.advanced"

    def __init__(self):
        super().__init__()


class EmptyFound(Event):
    id = "jack.empty"

    def __init__(self, at: JackLocation):
        super().__init__()
        self.at = at


class ClueFound(Event):
    id = "jack.clue"

    def __init__(self, at: JackLocation):
        super().__init__()
        self.at = at
