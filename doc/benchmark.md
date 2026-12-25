# Benchmark

The fixed ruler that decides whether a change made progress. It is not a new procedure: it is the framework's one evaluation with a fixed pool of opponents. How to use it to decide what to train next is in [the research guide](research-guide.md).

## One evaluation, three uses

The evaluation plays an agent (a checkpoint or a bot) against a weighted pool of opponents, a set number of games on set seeds, and reports its win rate, in total and per opponent, with its noise. What differs between its uses is only the pool and what the result is for:

| Use | Its pool | What the result is for |
|---|---|---|
| a run | the run's eval opponents | patience: is the run still gaining? |
| a league | the population, which changes every generation | the league's own rules: ratings, Nash mixes, when to stop |
| the benchmark | a pool of fixed anchors and challenger slots, changed only by a promotion | deciding whether an agent is better than the best kept so far |

The first two steer training and may change with any hypothesis. Only the benchmark judges progress.

## What a benchmark is

A file per game and version, `packages/train/config/benchmarks/<game>/v<n>.toml`, never edited once written. Each population's pool (one for a symmetric game) is two lists of agents, bots by name or checkpoints:

| Part | What | Changes |
|---|---|---|
| **anchors** | the base set the benchmark starts with | never: in every version |
| **challengers** | `challengers` slots, filled by promotions with the best agents seen | at a promotion |

and `games` (each member's games), `seed` (the first seed of its games), `fresh-seed` (the first of a confirmation's), `challengers` (the number of challenger slots) and `episode` (left out: the game's whole game). Its code is `thoth.train.benchmark`. It knows no study: whoever uses it passes the agents it measures.

It measures **an agent**, for a side: the agent plays that side against that side's pool, anchors and challengers (from both seats in a symmetric game), as a run's evaluation plays its eval opponents (`train/evaluation_matches.py`, with the benchmark's pool, games and seed). A run is represented by the agent it produced, its `last.pt`; a league by each population's pick.

## Measuring

```
uv run benchmark <agent> [<agent> ...] [--side <side>] [--fresh-seeds]
```

Each agent's score: **its mean over the whole pool** (every member's games together) with its noise, the number decisions are made from; **its mean over the anchors alone** with its noise, which compares across every version since the anchors never change; its worst member; each member's rate; and the members it trained against (from its record), so an overlap between training and the ruler is visible. Nothing else: comparing two agents is measuring both. A checkpoint plays its own side; a bot needs `--side`. A score is kept beside its agent under the version (`<agent>.benchmark-<game>-v<n>.json`, `-fresh` on fresh seeds; a bot's in `training/benchmarks/<game>/`), so an agent is measured once per version.

`--fresh-seeds` measures on other games than the benchmark's own, against the same members: a confirmation that a gain isn't selected for the benchmark's games.

## Promoting: a showdown for the challenger slots

```
uv run benchmark propose <agent> [<agent> ...]   # the showdown: which agents would hold the challenger slots; writes nothing
uv run benchmark promote <agent> [<agent> ...]   # the same showdown, written as the next version
```

The candidates are the agents given and the current challengers. Each is ranked by its score as an agent of its own population against that population's pool on the current version: a Jack that would join the police's pool is ranked by its score against the police pool (the current best police), and in a symmetric game a player by its score against the pool itself. The best `challengers` of them hold the slots; the rest leave. The anchors stay as they are. `promote` writes the next version beside the current one; scores compare only within a version (and the anchors' mean across all of them).

There is no rule for when: a person, or a study's outer loop, promotes when they choose, with the agents they choose. Ranking by score against the whole pool, rather than against the latest champion, keeps the challengers from following self-play round a circle, and the anchors would show such a circle if it happened.

## The first benchmarks

- Letters from Whitechapel (`whitechapel/v1.toml`): the police's anchors fast4's, fast3's and fast1's Jack picks (`training/leagues/<league>/deploy/jack.pt`) and `evasive`; Jack's their police picks and `heuristic`; no challengers yet; 200 games a member, whole games.
- Connect Four (`connect_four/v1.toml`): anchors `random` and `greedy`, no challengers yet, 200 games a member.
