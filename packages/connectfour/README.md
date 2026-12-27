# Connect Four

Connect Four as a game of THOTH: PettingZoo's `connect_four_v3` wrapped as a plug-in, registered as `connect_four`. Red moves first and yellow second. Four in a row wins, and a full board without one is a draw. PettingZoo's environment supplies the rules, the observation (the board from the mover's point of view), the action mask and the outcome. This package adapts them to the framework (`connect_four_env.py`) and adds bots, representations, a probe and a viewer. It is the worked example of wrapping an existing PettingZoo game ([how-to](../../doc/howto.md#add-a-game)).

The game is **symmetric** (`ConnectFourGame.symmetric`): both seats see and play the board alike. One player therefore plays both seats:

- a run trains one network for either seat, its seat drawn each game;
- an evaluation plays each opponent half its games from each seat (`eval/seat/<seat>/win_rate` in TensorBoard);
- a league keeps one population, which plays against itself.

A draw counts as half a win in every win rate.

| Module | What it is |
|---|---|
| `connect_four_env.py` | `ConnectFourEnv`: PettingZoo's env as a `TurnBasedEnv`, with no rules of its own |
| `connect_four_game.py` | `ConnectFourGame`: one episode (`game`), the metric `win`, rewards by the outcome alone (`OutcomeRewards`), flat networks (`mlp`) |
| `connect_four_representation.py` | the game's own representation (`default`): PettingZoo's observation, the board from the mover's point of view |
| `column_threats.py`, `column_forks.py`, `board_moves.py` | what a seat's board holds one and two moves ahead: each column's wins, blocks and drops under the other's win; forks made and allowed; a board after a drop |
| `threats_representation.py`, `tactics_representation.py`, `endgame_representation.py` | representations that add those to the board: `threats` (each column's threats), `tactics` (and its forks), `endgame` (and every empty cell that completes a four) |
| `random_bot.py`, `greedy_bot.py`, `careful_bot.py`, `tactician_bot.py`, `searcher_bot.py` | the bots: `random` plays any column; `greedy` wins at once if it can, else blocks, else plays any column; `careful` is greedy that never drops under the other's win; `tactician` also makes forks and allows none; `searcher` plays the best drop of a four-drop alpha-beta search (`negamax.py`) |
| `probes/` | the `blunders` probe: each player's missed wins and blocks, wins handed over, forks missed and allowed |
| `viewer.py` | the viewer: watch, replay, play |

It depends on `thoth-core`, `thoth-telemetry` (the viewer replays traces), PettingZoo and pygame. Players loaded from checkpoints need the `networks` extra (`thoth-agents`, so torch); in the workspace every package is installed anyway. The game and its bots run without torch (`make test-env` tests them that way).

## Train it

The configs are in `research/connect_four/`, with small budgets that run in minutes on a laptop. The league is self-play from scratch: its one population's base is `new`, a flat network of `[red.actor]`'s shape:

```sh
make train GAME=connect_four    # one PPO run against random, evaluated against random and greedy
make league GAME=connect_four  # self-play from a new network
```

A run's checkpoints and traces go to `training/checkpoints/<run>/`, and a league's to `training/leagues/<name>/` (its pick is `deploy/red.pt`: it plays either seat). `make traces TRACE=training/checkpoints` lists the traces, including the draws.

## Watch, replay, play

```sh
make connect-four                                                    # greedy (red) against random (yellow)
make connect-four ARGS="--red training/leagues/c4/deploy/red.pt --yellow greedy"
make connect-four ARGS="--replay training/checkpoints/<run>/traces/eval-4096 --game 3"
make connect-four ARGS="--play red --yellow training/leagues/c4/deploy/red.pt"
```

Without make, run `uv run --all-packages python -m connectfour.viewer` with the same flags. The board is PettingZoo's own, drawn with its `render_mode="human"`, and the window's title says whose turn it is or how the game ended. Yellow's pieces are black on PettingZoo's board.

| Key | Effect |
|---|---|
| space | pause or go on |
| right arrow | one move on (pauses) |
| left arrow | one move back (pauses); moves already played are played again, never chosen anew |
| 1 to 7, or a click on a column | drop your piece (`--play`, on your turn) |
| n | a new game |
| q, Escape | quit |
