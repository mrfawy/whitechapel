"""The self-play league, one class per file.

league.py               League: bootstrap, then generation after generation, its learners' runs
population.py           Population: the players, base networks, who joins (no one leaves)
matchmaker.py           Matchmaker: the matches it plays itself (the pools' first, top-ups, benchmarks, probes)
league_workers.py       LeagueWorkers: the trainer, match player and policy maker the league uses
learner_slot.py         LearnerSlot: one learner's run (generation, side, role)
opponent_mix.py         OpponentMix: a learner's opponents and their weights
league_config.py        LeagueConfig: how a league runs (the command line's options)
league_side.py          LeagueSide: one side's table (pool, budgets, base, rewards, PPO settings, a new base's shape)
registry.py, models/    the league's records in sqlite (SQLAlchemy ORM): four record sets over one session,
                        population (player_records.py), matches, benchmarks, generations (runs, their
                        last evaluation's games, and verdicts)
payoff_table.py         PayoffTable: the table of match results, empty where a pair never met
match_totals.py         MatchTotals: the results added up
own_metric.py           the game's own metric a match counts the hits of
league_ratings.py       LeagueRatings: every player and benchmark rated (train/rating_fit.py, the benchmark's)
hardest_to_beat.py      the players hardest to beat, by worst case: the deployment pick
mixes.py                each learner's opponents: AlphaStar's shares and PFSP weightings
match_seeds.py          the seeds of its matches (the matches themselves: train/matches/)
league_run_job.py       LeagueRunJob: a learner's run, for train/parallel_runs.py
league_curves.py        the TensorBoard curves
progress.py, progress_plots.py  the report: strength, ratings, the payoff table, the verdict
standings.py            the standings (make league-status)
deployment.py           each side's deployment pick (make league-best)
__main__.py             the command line (make league)
"""
