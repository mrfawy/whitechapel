# thoth-research

The research loop's tools ([research guide](../../doc/research-guide.md), [the queue](../../doc/queue.md), [the benchmark](../../doc/benchmark.md)): one study per game, its constraints, a board of jobs, runners that take them, the keep rule and its log. It knows no game: a study names its game, and reaches it through `core`'s protocols and the trainer.

- **A study** (`study.py`, `study_setup.py`): a game's constraints (`constraints.py`, `config/<game>/`: one file per kind of job, a partial run or league config that always wins, laid over every job of its kind as it starts), the game's benchmark, and its folder `training/research/<game>/`: `queue.sqlite` (the jobs and the log), `runs/<label>/`, `leagues/<label>/`, `runner.log`.
- **The board** (`models/`, `job_queue.py`): jobs (a run config or a league config, as written for `make train` or `make league`; once started, the config it ran with), their states and their order; a runner's claim is one conditional update, so two runners never take one job. A job that names another's agent waits for it (`named_jobs.py`).
- **What each kind of job does** (`job_types.py`: `run_job_type.py`, `league_job_type.py`): its constraints file, check its config, run it, the decisions it trained, its agents, and what follows their judging (a league's picks to the benchmark's showdown, `benchmark promote`'s).
- **The runner** (`runner.py`, `runner_process.py`, `process_launcher.py`, `job_process.py`): the jobs of a gone runner of this host back to waiting, then each job in a process of its own, `--parallel` at a time; a done job judged by the keep rule on the benchmark's active pool (`judge.py`, `keep_rule.py`) and logged (`study_log.py`).
- **The commands**: `queue` (`queue_command.py`: add, next, cancel, list, show, log) and `runner` (`runner_command.py`); the benchmark's command is the trainer's (`thoth.train.benchmark`). `make queue ARGS="--game <game> ..."`, `make runner ARGS="--game <game>"`, `make remote-runner`.

How to start a study: [how-to](../../doc/howto.md#start-a-study). How it fits with the other packages: [architecture](../../doc/architecture.md).
