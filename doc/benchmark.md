# Benchmark

The fixed ruler that decides whether a change made progress. It is not a new procedure: it is the framework's one evaluation with a fixed pool of opponents. How to use it to decide what to train next is in [the research guide](research-guide.md).

## One evaluation, three uses

The evaluation plays an agent (a checkpoint or a bot) against a weighted pool of opponents, a set number of games on set seeds, and reports its win rate, in total and per opponent, with its noise. What differs between its uses is only the pool and what the result is for:

| Use | Its pool | What the result is for |
|---|---|---|
| a run | the run's eval opponents | patience: is the run still gaining? |
| a league | the population, which changes every generation | the league's own rules: ratings, Nash mixes, when to stop |
| the benchmark | its fixed anchors and the challengers of its latest promotion | deciding whether an agent is better than the best kept so far |

The first two steer training and may change with any hypothesis. Only the benchmark judges progress.

## What a benchmark is

Two files per game:

| File | Written by | Holds | Changes |
|---|---|---|---|
| **its config**, `packages/train/config/benchmarks/<game>.toml` | a person, once | each population's **anchors**, under `[anchors]` by side (`police = [...]`: bots by name or checkpoints; one population for a symmetric game), `challengers` (the number of challenger slots), `games` (each member's games), `seed` (the first seed of its games; left out: 0), `episode` (left out: the game's whole game) | never |
| **its log**, `training/benchmarks/<game>/log.jsonl` | the benchmark itself | one record per promotion, appended: when, which league it came from, the challengers it chose with their showdown scores, and whom they replaced | appended only |

**The active pool** of a population is its anchors and the challengers of the log's latest record; with an empty log, its anchors alone. A record's place in the log (0: the anchors alone) is only history: it says which pool a result was measured on, and nothing decides anything from it. Its code is `thoth.train.benchmark`; it knows no study: whoever uses it passes the agents it measures.

It measures **an agent**, for a side: the agent plays that side against that side's active pool (from both seats in a symmetric game), as a run's evaluation plays its eval opponents (`train/evaluation_matches.py`, with the pool, games and seed). A run is represented by the agent it produced, its `last.pt`; a league by each population's pick.

## Measuring

```
uv run benchmark --game <game> <agent> [<agent> ...] [--side <side>]
```

Each agent's score: **its mean over the active pool** (every member's games together) with its noise, the number decisions are made from; **its mean over the anchors alone** with its noise, which compares across the whole log since the anchors never change; its worst member; each member's rate; the members it trained against (from its record), so an overlap between training and the ruler is visible; and the log record its pool came from. Nothing else: comparing two agents is measuring both. A checkpoint plays its own side; a bot plays the side of the one population that has a bot of its name, and `--side` says which when both have one (Whitechapel's `random`). That is the one rule for an agent named on its own, wherever a command takes one (`agents/agent_side.py`).

A score is kept beside its agent (a bot's in `training/benchmarks/<game>/`), under a fingerprint of the exact pool it was measured on (its members, games and seed): an agent is measured once per pool, and when a promotion changes the pool its score is simply measured again the next time it is asked for.

## Promoting: a showdown for the challenger slots

```
uv run benchmark --game <game> propose <agent> [<agent> ...]                    # the showdown: which agents would hold the challenger slots; writes nothing
uv run benchmark --game <game> promote <agent> [<agent> ...] [--source <label>]   # the same showdown, appended to the log if the slots change
```

The candidates are the agents given and the current challengers. Each is ranked by its score as an agent of its own population against that population's active pool: a Jack that would join the police's pool is ranked by its score against the police's pool (the current best police), and in a symmetric game a player by its score against the pool itself. The best `challengers` of them hold the slots; the rest leave. The anchors stay as they are. `promote` appends a record only when the slots change; `--source` names what the candidates came from (a league's name). A bot as a candidate plays its side as when measuring.

There is no rule for when: a study promotes after each league it ran (its picks are the agents given), and a person may promote with agents of their choosing. Ranking by score against the whole pool, rather than against the latest champion, keeps the challengers from following self-play round a circle, and the anchors would show such a circle if it happened.

## The first benchmarks

- Letters from Whitechapel (`whitechapel.toml`): the police's anchors fast4's, fast3's and fast1's Jack picks (`training/leagues/<league>/deploy/jack.pt`) and `evasive`; Jack's their police picks and `heuristic`; 200 games a member, whole games.
- Connect Four (`connect_four.toml`): anchors `random` and `greedy`, 200 games a member.
