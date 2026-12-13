# whitechapel-train

A trainer for two-sided, turn-based games: masked PPO runs of one side against a frozen opponent (Tianshou), warm-ups that copy a scripted teacher, a self-play league (PSRO with AlphaStar's main and exploiters, Nash averaging, a worst-case deployment pick), and network selection. It knows games only through `whitechapel.core.game.Game`: make your package a plugin (a module in the `whitechapel.plugins` entry points whose game class is decorated `@GAMES.register`), name it with `--game`, and the same commands train it.

The commands (`python -m whitechapel.train.train`, `.league`, `.curriculum`, `.network_select`, `.showdown`) take their options from a TOML file (`--config`); they write under `training/` in the working directory. In this repository, `make train`, `make league` and the others run them with the files in `packages/train/config/`; `doc/training-manual.md` walks through a league.
