"""The research loop's tools: a study per game, its queue of jobs, the
runners that take them, the keep rule and its log, the outer loop. One class
per file.

study.py, study_setup.py    Study: a game's harness, benchmark, folder and records
harness.py                  Harness: what is fixed in a study (run_length.py, league_rules.py)
models/, job_queue.py, study_log.py   the jobs and the log, in sqlite (SQLAlchemy ORM)
job_types.py                what each kind of job does (run_job_type.py, league_job_type.py)
runner.py                   Runner: claims jobs, starts them (process_launcher.py, job_process.py), records them
judge.py, keep_rule.py      the keep rule applied to a finished job, and logged
outer_loop.py               OuterLoop: a league when progress stops (league_recipe.py), a promotion proposed
queue_command.py, runner_command.py, benchmark_command.py   the commands
"""
