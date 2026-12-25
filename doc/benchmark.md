# Benchmark

The fixed ruler that decides whether a change made progress. It is not a new procedure: it is the framework's one evaluation with a fixed pool of opponents. How to use it to decide what to train next is in [the research guide](research-guide.md).

## One evaluation, three uses

The evaluation plays an agent (a checkpoint or a bot) against a weighted pool of opponents, a set number of games on set seeds, and reports its win rate, in total and per opponent, with its noise. What differs between its uses is only the pool and what the result is for:

| Use | Its pool | What the result is for |
|---|---|---|
| a run | the run's eval opponents | patience: is the run still gaining? |
| a league | the population, which changes every generation | the league's own rules: ratings, Nash mixes, when to stop |
| the benchmark | a fixed pool, changed only by a person | deciding whether an agent is better than the best kept so far |

The first two steer training and may change with any hypothesis. Only the benchmark judges progress.

## What a benchmark is

A file per game and version, `benchmarks/<game>/v<n>.toml`, never edited once written: each side's pool (one pool for a symmetric game), the games per member, the seed and the episode.

It measures **an agent**, for a side: the agent plays that side against that side's pool (from both seats in a symmetric game). A run is represented by the agent it produced, its `last.pt`. The noise of a score shrinks with the benchmark's games, so a benchmark plays enough games per member for a band narrow enough to decide by.

## Measuring

```
uv run benchmark <agent> [<agent> ...] [--baseline <agent>]
```

Each agent's score: the mean over the pool with its noise, its worst member, and each member's rate. With a baseline, each agent's difference from it, with that difference's noise. A score is saved next to its agent under the benchmark's version, so an agent is measured once per version. No verdicts in the measurement itself: the scores and their noise are what decisions are made from, and the noise is always computed the same way, in code. The research loop's keep rule (an agent is kept when its score exceeds the kept best's beyond the difference's noise) is a script that reads these numbers ([research guide](research-guide.md#keeping-and-the-log)).

`--fresh-seeds` measures on other games than the benchmark's own, against the same members: a confirmation that a gain isn't selected for the benchmark's games, taken at milestones (a proposed promotion, a report).

Alongside each score, the benchmark members the agent trained against (from its record), so an overlap between training and the ruler is visible.

## Changing the pool

Set once, when a game's benchmark is written. Later it changes only by a promotion a person approves:

```
uv run benchmark propose                              # by the harness's rules: what a promotion would add and retire, and why; writes nothing
uv run benchmark promote --add <agent> [--retire <member>]   # the person's approval: writes the next version
```

- **`propose`** applies the rules in the game's harness (`research/<game>.toml`): a promotion is due when the kept best's mean on the benchmark is above a set level (the pool no longer tells agents apart); it would add kept agents at least as strong as the strongest member of their side's pool, and retire only members every measured agent beats. It shows the candidates' scores, including on fresh seeds.
- **`promote`** writes the next version beside the current one, and measures the kept best agents on it, so their history carries on. Scores compare only within a version.
- **Older strong members stay:** with self-play, a new champion can beat the last one and lose to an older one; keeping strong members keeps the ruler from following such a circle.

The research loop never writes a benchmark; it measures with it, and its outer loop may only propose.

## The first benchmarks

- Letters from Whitechapel: the police against fast4's, fast3's and fast1's Jack picks and `evasive`; Jack against their police picks and `heuristic`.
- Connect Four: `random` and `greedy`, to be promoted from as stronger agents appear.
