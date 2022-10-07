from stable_baselines3.common.vec_env import DummyVecEnv 
from SnekEnv import SnekEnv
def getEnv(delay=0.0):
    env = SnekEnv(delay)
    return env

def checkenv():
    # It will check your custom environment and output additional warnings if needed
    from stable_baselines3.common.env_checker import check_env
    check_env(getEnv())
