"""The research loop's tools: a study per game, its constraints, its board
of jobs and the runners that take them. One class per file.

study.py, study_setup.py    Study: a game's folder and its board
constraints.py              Constraints: a partial run or league config that always wins, a file a kind
models/, job_queue.py       the jobs, in sqlite (SQLAlchemy ORM)
job_types.py                what each kind of job does (run_job_type.py, league_job_type.py)
runner.py                   Runner: claims jobs, starts them (process_launcher.py), records them,
                            returns a gone runner's (runner_process.py)
job_process.py              a job's process: its config under the constraints, checked, then run
queue_command.py, runner_command.py   the commands
"""
