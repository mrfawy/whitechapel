"""The self-play league (doc/rl-review.md R6.3), one class per file.

league.py               League: bootstrap, then generation after generation
league_config.py        LeagueConfig: how a league runs (the command line's options)
league_side.py          LeagueSide: one side's table (its roles, budgets and base network)
registry.py, models/    the league's records in sqlite (SQLAlchemy ORM)
meta_game.py, nash.py   the table of match results and its Nash equilibrium
mixes.py                the opponent mix a main trains against
pruning.py              which networks a side retires
matches.py              evaluation matches (and their seeds)
league_curves.py        the TensorBoard curves
standings.py            the standings (make league-status)
deployment.py           each side's deployment pick (make league-best)
__main__.py             the command line (make league)
"""
