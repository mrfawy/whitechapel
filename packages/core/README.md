# thoth-core

What the games, the networks and the trainer share, with no game and no torch in it.

- `game.py` (`Game`), `side.py`, `policy.py`, `scripted_policy.py`: a two-sided, turn-based game as the trainer sees it, and the players of its sides; `episode_end.py` (`EpisodeEnd`): how an episode ended, a draw counting half; `seats.py`: who plays which seat, a side's own or, in a symmetric game, either.
- `outcome_rewards.py` (`OutcomeRewards`): the reward settings of a game rewarded by its outcome alone.
- `turn_based_env.py` (`TurnBasedEnv`): the base of every game's PettingZoo environment (observations, masks, rewards, shaping); `graph_spec.py` (`GraphSpec`): a side's observation as a graph.
- `registry.py` and the registries `game_registry.py` (`GAMES`), `policy_registry.py` (`POLICIES`), `oracle_registry.py` (`ORACLES`: a seat's perfect player, which only measures): plugins found through entry points.
- `option.py`, `config_options.py`, `config_arguments.py`: a config field declared once becomes a command's flag and a TOML key; `testing/`: test helpers.

How it fits with the other packages: [architecture](../../doc/architecture.md).
