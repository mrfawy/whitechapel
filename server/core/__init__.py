"""What the game, the trained players and the trainer share: the protocols each
side of the split implements or uses, and small helpers with no game in them.
Nothing here imports the game, torch or the trainer.

    core/
      game.py              Game: a two-sided game as the trainer sees it
      side.py              Side: one of a game's sides
      policy.py            Policy: whatever chooses a side's actions
      reward_settings.py   RewardSettings: a game's reward weights and discounts
      episode_end.py       EpisodeEnd: who won an episode, and what else it met
      graph_spec.py        GraphSpec (NodeType, GraphHead): a side's observation as a graph
      warm_up.py           WarmUp: what a side's new network copies before the league
      metrics.py           the rates learners are measured by
      play_episode.py      playEpisode: one episode between two policies
      load_game.py         loadGame: a game named in a config file
      config_arguments.py  a command's options read from a TOML file
"""
