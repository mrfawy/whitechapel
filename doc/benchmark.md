# Benchmark

The fixed ruler that decides whether a change made progress. It is not a new procedure: it is the framework's one evaluation with a fixed pool of opponents.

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

Each agent's score: the mean over the pool with its noise, its worst member, and each member's rate. With a baseline, each agent's difference from it, with that difference's noise. A score is saved next to its agent under the benchmark's version, so an agent is measured once per version. No verdicts: the scores and their noise are what decisions are made from (keep a change only when its difference exceeds its noise), and the noise is always computed the same way, in code.

Alongside each score, the benchmark members the agent trained against (from its record), so an overlap between training and the ruler is visible.

## Changing the pool

Set once, when a game's benchmark is written. Later, only a person changes it, when the pool no longer tells players apart:

```
uv run benchmark promote --add <agent> [--retire <member>]
```

It shows the new member's own score (as strong as the members it joins), writes the next version beside the current one, and measures the current best agents on it, so their history carries on. Scores compare only within a version. The research loop never changes a benchmark; it only measures with it.

## The research loop's goal

A fixed compute budget, in training decisions, spent on trials, to find the agent that scores best on the benchmark:

- **a run or a selection**: cheap, tests a setting or a component against fixed opponents;
- **a league** of a set number of generations: costly, tests a whole plan and makes stronger opponents than its pool; each generation's pick is measured, so a league that stalls is seen early and stopped.

Each trial declares its budget; patience returns what a run doesn't need. A trial's agent is kept only if its benchmark score beats the kept best beyond noise. Training luck (another seed trains another agent) is the trials' concern: a promising change is worth repeating under another seed.

## The first benchmarks

- Letters from Whitechapel: the police against fast4's, fast3's and fast1's Jack picks and `evasive`; Jack against their police picks and `heuristic`.
- Connect Four: `random` and `greedy`, to be promoted from as stronger agents appear.
