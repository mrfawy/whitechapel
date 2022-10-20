


if __name__ == '__main__':  
    models_dir = "models/PPO"
    logdir = "logs"



    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--train',action='store_true', help='train model') 
    args = parser.parse_args()
    if  args.train:
        import ModelTrainer
        ModelTrainer.doTrain(models_dir,logdir)

    import ModelDemoPlayer
    ModelDemoPlayer.doPlay(models_dir)


