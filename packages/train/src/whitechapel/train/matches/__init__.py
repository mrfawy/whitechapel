"""Evaluation matches: whole games between a game's two sides on fixed seeds
(matches.py), one MatchJob each, played in worker processes (train/workers.py);
and how many to play. Every evaluation game is played until a stopping rule has
its answer, never a fixed count: the precision rule (one player's rate, until its
noise is small enough) and the paired rule (two players on the same games, until
their difference is clear), over SharedGames (shared_games.py)."""
