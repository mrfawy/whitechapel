"""The benchmark: a game's fixed ruler, which decides whether an agent is better
than the best kept so far, one class per file.

benchmark.py, benchmark_anchors.py   Benchmark: a game's config, never changed: each
                        population's anchors, its challenger slots, games, seeds, episode
benchmark_log.py, promotion.py   BenchmarkLog: the promotions, appended (Promotion)
active_pool.py          ActivePool: the anchors and the latest promotion's challengers
benchmark_ruler.py      BenchmarkRuler: an agent measured on the active pool, the
                        framework's one evaluation (train/evaluation_matches.py), its score
                        cached beside it under the pool's fingerprint
benchmark_score.py      BenchmarkScore: an agent's score, per member, its means with their noise
showdown.py, pool_showdown.py, challenger.py   Showdown: who holds the challenger slots
__main__.py             the benchmark command: measure, propose, promote (ruler_settings.py)
"""
