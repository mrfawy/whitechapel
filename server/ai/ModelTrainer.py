# Train model
import EnvLoader
import gym
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback, EveryNTimesteps ,EvalCallback
from stable_baselines3 import PPO
from stable_baselines3 import DQN
import os

def trainModel(env,env_eval,steps,models_dir,logdir):    
    best_models_dir = f"{models_dir}/best"
    
    for d in [models_dir,logdir]:
        if not os.path.exists(d):
            os.makedirs(d)

    env.reset()
    
   

    model = PPO('MlpPolicy', env, verbose=1, tensorboard_log=logdir)
    # model = DQN('MlpPolicy', env, verbose=1, tensorboard_log=logdir)
    
    checkpoint_callback = CheckpointCallback(save_freq=10000, save_path=models_dir)
    eval_callback = EvalCallback(env_eval, best_model_save_path=best_models_dir,
                             log_path=logdir, eval_freq=10000)
    # Create the callback list
    # callback = CallbackList([checkpoint_callback, eval_callback])
    callback = CallbackList([checkpoint_callback])
    
    return model.learn(steps, callback=callback)
    
def doTrain(models_dir,logdir):
    env =EnvLoader.getEnv()
    env_eval =EnvLoader.getEnv()
    trainModel(env,env_eval,3e5,models_dir,logdir)

