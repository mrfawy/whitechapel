# thoth-research

The research loop's tools ([research guide](../../doc/research-guide.md), [the queue](../../doc/queue.md), [the benchmark](../../doc/benchmark.md)): one study per game, a queue of jobs, runners that take them, the keep rule and its log, and the outer loop. It knows no game: a study names its game, and reaches it through `core`'s protocols and the trainer.

- **A study** (`study.py`, `study_setup.py`): a game's harness (`harness.py`: the benchmark version, every run's length, the total budget, the outer loop's rules), its benchmark version, and its folder `training/research/<game>/`: `queue.sqlite` (the jobs and the log), `runs/<label>/`, `leagues/<label>/`, `runner.log`, `proposal.txt`.
- **The queue** (`models/`, `job_queue.py`): jobs (a run config or a league config, as written for `make train` or `make league`), their states and priorities; a runner's claim is one conditional update, so two runners never take one job. A job that names another's agent waits for it (`named_jobs.py`).
- **What each kind of job does** (`job_types.py`: `run_job_type.py`, `league_job_type.py`): check its config, run it, the decisions it trained, its agents.
- **The runner** (`runner.py`, `process_launcher.py`, `job_process.py`): each job in a process of its own, `--parallel` at a time; a done job judged by the keep rule (`judge.py`, `keep_rule.py`) and logged (`study_log.py`), then the outer loop (`outer_loop.py`, `league_recipe.py`): a league when a population stops improving, a promotion's proposal when its kept best scores above the harness's level.
- **The commands**: `queue` (`queue_command.py`: add, list, show, log, promote, demote, remove, release, stop), `runner` (`runner_command.py`) and `benchmark` (`benchmark_command.py`: measure, propose, promote; the benchmark itself is `thoth.train.benchmark`). `make queue ARGS="--game <game> ..."`, `make runner ARGS="--game <game>"`, `make benchmark ARGS="--game <game> ..."`, `make remote-runner`.

How to start a study: [how-to](../../doc/howto.md#start-a-study). How it fits with the other packages: [architecture](../../doc/architecture.md).
