# whitechapel-train

A trainer for two-sided, turn-based games: masked PPO runs of one side against frozen opponents, each run one definition its tools fill (Tianshou), warm-ups that copy a scripted teacher, a self-play league (PSRO with AlphaStar's main and exploiters, Nash averaging, a worst-case deployment pick), and network selection. It knows games only through `whitechapel.core.game.Game`: name your game's module in the `whitechapel.games` entry points of your package (its game class decorated `@GAMES.register`), name it with `--game`, and the same commands train it.

The commands (`python -m whitechapel.train.train`, `.league`, `.curriculum`, `.network_select`, `.showdown`) take their options from a TOML file (`--config`); they write under `training/` in the working directory. In this repository, `make train`, `make league` and the others run them with the files in `packages/train/config/`; `doc/training-manual.md` walks through a league.
