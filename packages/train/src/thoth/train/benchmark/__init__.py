"""The benchmark: a game's fixed ruler, which decides whether an agent is better
than the best kept so far, one class per file.

benchmark.py            Benchmark: a game's file per version, each population's pool,
                        its games, seeds and episode; the next version a promotion writes
benchmark_pool.py       BenchmarkPool: one side's table of the file
benchmark_ruler.py      BenchmarkRuler: an agent measured on it, the framework's one
                        evaluation (train/evaluation_matches.py) with the benchmark's
                        pool, its score cached beside it
benchmark_score.py      BenchmarkScore: an agent's score, per member, with its noise
promotion_rules.py      PromotionRules: when a promotion is due, what it would add and retire
proposal.py, pool_proposal.py, promotion_candidate.py   what the rules propose
"""
