"""Engine facts the learning code reads, as plain indices. The env's games always
know them; a mirrored board (play/) may not know Jack's, and before the first
night nobody is active: then these raise ValueError instead of failing later
on a None."""

from whitechapel.env.components.track.actor import Actor
from whitechapel.env.components.track.actor_type import ActorType
from whitechapel.env.engine import Engine
from whitechapel.env.fsm.state import State


def jackSpot(game: Engine) -> int:
    """Jack's spot (its idx)."""
    loc = game.trackingFacade.getJackLoc()
    if loc is None:
        raise ValueError("Jack's spot isn't known")
    return loc.idx


def hideoutSpot(game: Engine) -> int:
    """Jack's hideout (its spot idx)."""
    goal = game.trackingFacade.getJackGoal()
    if goal is None:
        raise ValueError("Jack's hideout isn't known")
    return goal.idx


def activeActor(game: Engine) -> Actor:
    """Who acts now."""
    actor = game.trackingFacade.getActiveActor()
    if actor is None:
        raise ValueError("nobody acts before the first night's setup")
    return actor


def currentState(game: Engine) -> State:
    """The rules' state the game is in."""
    state = game.fsm.currentState
    if state is None:
        raise ValueError("the game hasn't started")
    return state


def officerCrossing(game: Engine, officer: ActorType) -> int:
    """Where an officer stands (a crossing idx)."""
    loc = game.trackingFacade.getPoliceLocation(Actor(actorType=officer))
    if loc is None:
        raise ValueError(f"{officer.value} isn't on the board")
    return loc.idx
