# thoth-train

The trainer for any game that implements `core`'s `Game`: one run at a time by PPO or imitation, the league built on it, and the benchmark.

- `train.py` (`make train`), `train_config.py`, `ppo_run.py`, `imitation/`, `patience.py`: one run, its config, its objectives, when it stops.
- `run_evaluator.py`, `evaluation_matches.py`, `evaluation_log.py`: a run's evaluations, the same for both objectives: matches against the eval opponents, a checkpoint each and, with `telemetry` on, their games traced (the `telemetry` package).
- `matches/`: games between any two players; `league/` (`make league`): the self-play league, each side from its base; `benchmark/` (`make benchmark`): a game's fixed ruler (`research/<game>/benchmark.toml`, its anchors; its log of promotions in `training/benchmarks/<game>/`), an agent measured on its active pool with its score cached beside it, and the showdown for its challenger slots.
- `stop_flag.py`: a job ended cleanly at its next evaluation or generation (`queue cancel`).
- `diagnostics/`: probes of a run's networks; `paths.py`: where everything goes under `training/`.
- Commands read a TOML file (`--config`); this repository's are each game's study settings, `research/<game>/` at the root.

How it fits with the other packages: [architecture](../../doc/architecture.md); operating a league: [training manual](../../doc/training-manual.md).
