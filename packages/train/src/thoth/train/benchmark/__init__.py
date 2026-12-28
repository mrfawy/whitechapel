"""The benchmark: a game's ruler, which decides whether an agent is better
than everything kept so far, and rates every agent it played; one class per file.

benchmark.py            Benchmark: a game's config, never changed: each population's
                        anchors, the games of a match, the seed, the episode
benchmark_store.py      BenchmarkStore: its records in one sqlite file (models/): its
                        versions (benchmark_version.py: 0 the anchors, one more with each
                        promotion, the members each added as Entrant, its mixes once
                        solved), every match it played, every measurement
result_table.py         ResultTable: every match, by pair (contestant.py: an agent of a population)
active_mix.py           ActiveMix: the latest version's members and their mix, a
                        softmax of their ratings, solved once from the table and
                        fixed; each population's best member
benchmark_ruler.py      BenchmarkRuler: the version's missing matches played and its mix
                        solved, and an agent measured against the rival's mix once per
                        version, the framework's one evaluation (train/evaluation_matches.py)
benchmark_score.py      BenchmarkScore: an agent's score against the mix, per member, and its bar
promoter.py             Promoter: the candidates that beat the mix made members
ratings.py              Ratings: every agent of the table rated (train/rating_fit.py: Bradley-Terry on Elo's scale)
__main__.py             the benchmark command: measure, propose, promote, ratings (ruler_settings.py)
"""
