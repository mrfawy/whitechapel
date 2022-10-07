models_dir = "models/PPO"
logdir = "logs"

import ModelTrainer
ModelTrainer.doTrain(models_dir,logdir)

import ModelDemoPlayer
ModelDemoPlayer.doPlay(models_dir)


