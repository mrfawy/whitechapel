from sb3_contrib import MaskablePPO
from stable_baselines3 import DQN
import EnvLoader

def loadModel(models_dir,env):
    # modelPath=f"{models_dir}/rl_model_1600000_steps"
    # modelPath=f"{models_dir}/best/best_model"
    # modelPath="./snake-ppo-model-v1"
    modelPath=f"{models_dir}/rl_model_1000000_steps"
    model=MaskablePPO.load(modelPath, env=env)
    # model=DQN.load(modelPath, env=env)
    return model

def getPolicyAction(env,obs,modelBased,model):
    if not modelBased:
        return env.action_space.sample()
    else:
        return model.predict(obs,action_masks=env.action_masks())[0]


def doPlay(models_dir):
    env = EnvLoader.getEnv(.05)
    model=loadModel(models_dir,env)
    episodes = 10
    for episode in range(episodes):
        done = False
        obs = env.reset()
        score=0
        while not done:
            
            
            action = getPolicyAction(env,obs,modelBased=True,model=model)
            obs, reward, done, info = env.step(action)
            score+=reward
            env.render()
          
        print(f"Episode:{episode}, Score:{score}")
    env.close()
