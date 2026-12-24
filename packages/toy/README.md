# whitechapel-toy

A toy chase on an 8-node graph that implements `core`'s `Game` in full, so the trainer's and the networks' tests need no Whitechapel. Only tests use it.

- `toy_side.py`, `toy_env.py`, `toy_game.py` (registered as `toy`), `toy_graph.py`, `toy_rewards.py`: the game.
- `random_bot.py`, `greedy_bot.py`, `tracker_bot.py`, `oracle_bot.py`, registered by `bots.py`.

It is the worked example for adding a game ([how-to](../../doc/howto.md#add-a-game)). How it fits with the other packages: [architecture](../../doc/architecture.md).
