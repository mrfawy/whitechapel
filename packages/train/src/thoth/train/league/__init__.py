"""The self-play league (doc/rl-review.md R6.3), one class per file.

league.py               League: bootstrap, then generation after generation, its learners' runs
population.py           Population: the players, base networks, who joins and who is retired, the meta-game
matchmaker.py           Matchmaker: the evaluation matches (missing pairs, top-ups, benchmarks, probes)
league_workers.py       LeagueWorkers: the trainer, match player and policy maker the league uses
learner_slot.py         LearnerSlot: one learner's run (generation, side, role)
opponent_mix.py         OpponentMix: a learner's opponents and their weights
league_config.py        LeagueConfig: how a league runs (the command line's options)
league_side.py          LeagueSide: one side's table (pool, budgets, base network, rewards, PPO and warm-up settings)
registry.py, models/    the league's records in sqlite (SQLAlchemy ORM): four record sets over one session,
                        population (player_records.py), matches, benchmarks, generations (runs and verdicts)
meta_game.py            the table of match results and its Nash equilibrium (train/nash.py)
match_totals.py         MatchTotals: the results added up (BenchmarkTotals: the benchmark's)
mixes.py                the opponent mix a main trains against
pruning.py              which networks a side retires
match_seeds.py          the seeds of its matches (the matches themselves: train/matches/)
league_run_job.py       LeagueRunJob: a learner's run, for train/parallel_runs.py
league_curves.py        the TensorBoard curves
standings.py            the standings (make league-status)
deployment.py           each side's deployment pick (make league-best)
__main__.py             the command line (make league)
"""
