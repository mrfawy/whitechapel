# whitechapel-train

The trainer for any game that implements `core`'s `Game`: one run at a time by PPO or imitation, and the selectors built on it.

- `train.py` (`make train`), `train_config.py`, `ppo_run.py`, `imitation/`, `patience.py`: one run, its config, its objectives, when it stops.
- `run_evaluator.py`, `evaluation_matches.py`, `evaluation_log.py`: a run's evaluations, the same for both objectives: matches against the eval opponents, a checkpoint each and, with `telemetry` on, their games traced (the `telemetry` package).
- `matches/`: games between any two players; `selection/` (`make select`): one setting varied over values; `league/`, `curriculum/` (`make league`): the self-play league and its warm-up.
- `diagnostics/`: probes of a run's networks; `paths.py`: where everything goes under `training/`.
- Commands read a TOML file (`--config`); this repository's are in `config/`.

How it fits with the other packages: [architecture](../../doc/architecture.md); operating a league: [training manual](../../doc/training-manual.md).
