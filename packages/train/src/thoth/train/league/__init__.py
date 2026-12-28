"""The self-play league, one class per file.

league.py               League: bootstrap, then generation after generation, its learners' runs
population.py           Population: the players, base networks, who joins (no one leaves), the table
matchmaker.py           Matchmaker: the evaluation matches (missing pairs, top-ups, benchmarks, probes)
league_workers.py       LeagueWorkers: the trainer, match player and policy maker the league uses
learner_slot.py         LearnerSlot: one learner's run (generation, side, role)
opponent_mix.py         OpponentMix: a learner's opponents and their weights
league_config.py        LeagueConfig: how a league runs (the command line's options)
league_side.py          LeagueSide: one side's table (pool, budgets, base, rewards, PPO settings, a new base's shape)
registry.py, models/    the league's records in sqlite (SQLAlchemy ORM): four record sets over one session,
                        population (player_records.py), matches, benchmarks, generations (runs and verdicts)
meta_game.py            the table of match results (the payoff table)
match_totals.py         MatchTotals: the results added up
league_ratings.py       LeagueRatings: every player and benchmark rated (train/rating_fit.py, the benchmark's)
hardest_to_beat.py      the players hardest to beat, by worst case: the deployment pick, a side's best
mixes.py                each learner's opponents: AlphaStar's shares and PFSP weightings
match_seeds.py          the seeds of its matches (the matches themselves: train/matches/)
league_run_job.py       LeagueRunJob: a learner's run, for train/parallel_runs.py
league_curves.py        the TensorBoard curves
progress.py, progress_plots.py  the report: strength, ratings, the payoff table, the verdict
standings.py            the standings (make league-status)
deployment.py           each side's deployment pick (make league-best)
__main__.py             the command line (make league)
"""
