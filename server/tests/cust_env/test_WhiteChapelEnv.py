from cust_env.WhiteChapelEnv import WhiteChapelEnv
import numpy as np

from fsm.GameEndState import GameEndState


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


def test_Terminated():
    env = WhiteChapelEnv(None)
    # force exit
    env.game.fsm.currentState = GameEndState(None, None, None, False, None)
    obs, rewards, terminated, truncated, infos = env.step({"jack": 0})
    assert terminated["jack"] == True
    assert terminated["police"] == True
    assert terminated["__all__"] == True
