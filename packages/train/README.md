# thoth-train

The trainer for any game that implements `core`'s `Game`: one run at a time by PPO or imitation, the league built on it, and the benchmark.

- `train.py` (`make train`), `train_config.py`, `ppo_run.py`, `imitation/`, `patience.py`: one run, its config, its objectives, when it stops.
- `run_evaluator.py`, `evaluation_matches.py`, `evaluation_log.py`: a run's evaluations, the same for both objectives: matches against the eval opponents, a checkpoint each and, with `telemetry` on, their games traced (the `telemetry` package).
- `matches/`: games between any two players; `league/` (`make league`): the self-play league, each side from its base; `benchmark/`: a game's fixed ruler (`config/benchmarks/<game>/v<n>.toml`), an agent measured on it with its score cached beside it, and a promotion's rules (its command, `benchmark`, is the research package's).
- `stop_flag.py`: a job ended cleanly at its next evaluation or generation (`queue stop`).
- `diagnostics/`: probes of a run's networks; `paths.py`: where everything goes under `training/`.
- Commands read a TOML file (`--config`); this repository's are in `config/`.

How it fits with the other packages: [architecture](../../doc/architecture.md); operating a league: [training manual](../../doc/training-manual.md).
