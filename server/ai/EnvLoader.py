from ChapelPoliceEnv import ChapelPoliceEnv
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.vec_env import VecMonitor


def getEnv(delay=0.0, single=False):
    if single:
        return ChapelPoliceEnv()

    # env = SnekEnv(delay)
    num_process = 8
    env = SubprocVecEnv([ChapelPoliceEnv for i in range(num_process)])
    # env=VecMonitor(env)
    # env=ChapelMdpSingleEnv()
    return env


def checkenv():
    # It will check your custom environment and output additional warnings if needed
    print("checking env..")
    from stable_baselines3.common.env_checker import check_env

    check_env(ChapelPoliceEnv())
