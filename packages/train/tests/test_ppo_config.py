"""PPO's settings (train/ppo_config.py)."""

import pytest

from whitechapel.train.ppo_config import PPOConfig


def test_the_buffer_holds_what_an_update_collects():
    PPOConfig(collectSteps=16384, buffer=16384)
    with pytest.raises(ValueError, match="raise buffer"):
        PPOConfig(collectSteps=16384)
