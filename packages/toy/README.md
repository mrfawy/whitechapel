# toy-chase

A toy chase on an 8-node graph that implements `core`'s `Game` in full, so the trainer's and the networks' tests need no Whitechapel. Only tests use it.

- `toy_side.py`, `toy_env.py`, `toy_game.py` (registered as `toy`), `toy_graph.py`, `toy_rewards.py`: the game.
- `random_bot.py`, `greedy_bot.py`, `tracker_bot.py`, `cheater_bot.py`, registered by `bots.py`.
- `chaser_oracle.py`, the chaser's oracle for the tests (the runner has none), registered by `oracles.py` with tic-tac-toe's.

It also holds a toy tic-tac-toe, a symmetric game (one player plays both seats) that can end in a draw, for the framework's tests of both: `tictactoe_side.py`, `tictactoe_env.py`, `tictactoe_game.py` (registered as `tictactoe`), its random bot `any_cell_bot.py`, its oracle `minimax_oracle.py` (perfect play, both seats), and `ordered_cells.py`, a test's stand-in that plays given cells (`DRAWING`: a drawn game).

It is the worked example for adding a game ([how-to](../../doc/howto.md#add-a-game)). How it fits with the other packages: [architecture](../../doc/architecture.md).
