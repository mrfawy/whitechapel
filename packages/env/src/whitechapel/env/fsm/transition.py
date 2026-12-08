from enum import Enum


class Transition(Enum):
    """What comes next, as a state asks for it: a state's onEntry and processCmd
    return one, or None to go on (env/fsm/fsm.py). The game FSM builds the next state
    (GameFSM.nextState, the one place that knows the order of the phases)."""

    hell = "hell"  # the night's setup
    escapeTheNight = "escapeTheNight"  # Jack's turn
    huntingTheMonster = "huntingTheMonster"  # the officers move
    cluesAndSuspicion = "cluesAndSuspicion"  # the officers search or arrest
    nightOver = "nightOver"  # Jack declared his escape: the next night, or after the last one he wins
    jackArrested = "jackArrested"  # the police win
    jackStuck = "jackStuck"  # Jack can't move, or used his last move without declaring: he loses
