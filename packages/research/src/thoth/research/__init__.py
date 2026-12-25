"""The research loop's tools: a study per game, its constraints, its board
of jobs, the runners that take them, the keep rule and its log. One class
per file.

study.py, study_setup.py    Study: a game's benchmark, folder, constraints and records
constraints.py              Constraints: a partial run config that always wins (run_config.py)
models/, job_queue.py, study_log.py   the jobs and the log, in sqlite (SQLAlchemy ORM)
job_types.py                what each kind of job does (run_job_type.py, league_job_type.py:
                            a league's picks to the benchmark's showdown once judged)
runner.py                   Runner: claims jobs, starts them (process_launcher.py, job_process.py),
                            records them, returns a gone runner's (runner_process.py)
judge.py, keep_rule.py      the keep rule applied to a finished job, and logged
queue_command.py, runner_command.py   the commands
"""
