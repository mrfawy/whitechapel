"""What the game, the trained players and the trainer share: the protocols each
side of the split implements or uses, and small helpers with no game in them.
Nothing here imports the game, torch or the trainer.

    core/
      game.py              Game: a two-sided game as the trainer sees it
      side.py              Side: one of a game's sides
      policy.py            Policy: whatever chooses a side's actions
      reward_settings.py   RewardSettings: a game's reward weights and discounts
      outcome_rewards.py   OutcomeRewards: the reward settings of a game rewarded by its outcome alone
      episode_end.py       EpisodeEnd: who won an episode (or nobody: a draw), and what else it met
      seats.py             who plays which seat: a side's own, or either in a symmetric game
      graph_spec.py        GraphSpec (NodeType, GraphHead): a side's observation as a graph
      warm_up.py           WarmUp: how an imitate run records a side's teacher
      policy_registry.py   PolicyRegistry, POLICIES: the scripted policies of every game, by side and name
      metrics.py           the rates learners are measured by
      turn_based_env.py    TurnBasedEnv: every game's environment, the rules left to the game
      observation_keys.py  the keys an observation and an episode's end are read by
      play_episode.py      playEpisode: one episode between two policies
      registry.py          Registry: the common code of every registry of plugins
      game_registry.py     GameRegistry, GAMES: the games by name
      config_arguments.py  a command's options read from a TOML file
      option.py            option(): a config field with its default and help, declared once
      config_options.py    addOptions, optionsOf: a config class's fields as a command's options
      side_registry.py     SideRegistry: the common code of the registries by side and name
      scripted_policy.py   ScriptedPolicy: the base of every game's bots
      auxiliary_target.py  AuxiliaryTarget: a fact a network may also learn to predict
"""
