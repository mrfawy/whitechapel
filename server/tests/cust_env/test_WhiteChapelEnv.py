from Game import GameStatus
from cust_env.WhiteChapelEnv import WhiteChapelEnv
from events.GameEvent import NightAdvanced
from events.JackEvent import (
    JackArrested,
    JackArrivedHideout,
    JackHasNoValidMoves,
    JackWon,
)
import numpy as np

from fsm.GameEndState import GameEndState, GameStatusReason


def test_reset():
    env = WhiteChapelEnv(None)
    obs, infos = env.reset(seed=42, options={})
    assert len(obs) == 1
    assert "jack" in obs


def test_step():
    env = WhiteChapelEnv(None)
    obs, infos = env.reset(seed=42, options={})
    assert len(obs) == 1
    assert "jack" in obs
    # pick a valid action
    validActions = np.where(obs["jack"]["action_mask"] == 1)[0]
    obs, rewards, terminated, truncated, infos = env.step({"jack": validActions[0]})
    assert len(obs) == 1
    assert "police" in obs
    assert len(terminated) == 3  # agents
    assert terminated["jack"] == False
    assert terminated["police"] == False
    assert terminated["__all__"] == False


def test_Terminated_NoValidMoves():
    env = WhiteChapelEnv(None)

    # force exit
    env.game.ee.emit(JackHasNoValidMoves.id, JackHasNoValidMoves())

    assert env.game.getStatus() == GameStatus.JACK_LOST
    obs, rewards, terminated, truncated, infos = env.step({"jack": 0, "police": 0})
    assert terminated["jack"] == True
    assert terminated["police"] == True
    assert terminated["__all__"] == True
    assert rewards["jack"] == -5
    assert rewards["police"] == 5


def test_Terminated_Arrested():
    env = WhiteChapelEnv(None)

    # force exit
    env.game.ee.emit(JackArrested.id, JackArrested())

    assert env.game.getStatus() == GameStatus.JACK_LOST
    obs, rewards, terminated, truncated, infos = env.step({"jack": 0, "police": 0})
    assert terminated["jack"] == True
    assert terminated["police"] == True
    assert terminated["__all__"] == True
    assert rewards["jack"] == -5
    assert rewards["police"] == 5


def test_Terminated_JackWon():
    env = WhiteChapelEnv(None)

    # force exit
    # simulate last night
    env.game.ee.emit(NightAdvanced.id, NightAdvanced(3)) #last night
    env.game.ee.emit(JackArrivedHideout.id, JackArrivedHideout(None))

    assert env.game.getStatus() == GameStatus.JACK_WON
    obs, rewards, terminated, truncated, infos = env.step({"jack": 0, "police": 0})
    assert terminated["jack"] == True
    assert terminated["police"] == True
    assert terminated["__all__"] == True
    assert rewards["jack"] == 5
    assert rewards["police"] == -5
