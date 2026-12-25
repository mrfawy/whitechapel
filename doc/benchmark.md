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

A file per game and version, `packages/train/config/benchmarks/<game>/v<n>.toml`, never edited once written: each population's pool (`[<side>] pool`, one for a symmetric game, its first seat's), each member a bot's name or a checkpoint, with a weight as `spec:weight`; `games`, the games a member plays (a pool's games are `games` times its members, shared by weight); `seed`, the first seed of its games; `fresh-seed`, the first of a confirmation's; and `episode` (left out: the game's whole game). Its code is `thoth.train.benchmark`: the file (`benchmark.py`), the measuring and caching (`benchmark_ruler.py`) and a promotion's rules (`promotion_rules.py`); its command is the research package's.

It measures **an agent**, for a side: the agent plays that side against that side's pool (from both seats in a symmetric game), as a run's evaluation plays its eval opponents (`train/evaluation_matches.py`, with the benchmark's pool, games and seed). A run is represented by the agent it produced, its `last.pt`; a league by each population's pick. The noise of a score shrinks with the benchmark's games, so a benchmark plays enough games per member for a band narrow enough to decide by.

## Measuring

```
uv run benchmark --game <game> <agent> [<agent> ...] [--baseline <agent>] [--side <side>] [--fresh-seeds] [--workers <n>]
```

(`make benchmark ARGS="..."` does the same.) It measures on the version the game's harness names. Each agent's score: the mean over the pool (every member's games together) with its noise, its worst member, and each member's rate. With a baseline, each agent's difference from it, with that difference's noise. A checkpoint plays its own side; a bot needs `--side`. A score is saved next to its agent under the benchmark's version (`<agent>.benchmark-<game>-v<n>.json`, `-fresh` on fresh seeds; a bot's in `training/benchmarks/<game>/`), so an agent is measured once per version. No verdicts in the measurement itself: the scores and their noise are what decisions are made from, and the noise is always computed the same way, in code. The research loop's keep rule (an agent is kept when its score exceeds the kept best's beyond the difference's noise) is a script that reads these numbers ([research guide](research-guide.md#keeping-and-the-log)).

`--fresh-seeds` measures on other games than the benchmark's own, against the same members: a confirmation that a gain isn't selected for the benchmark's games, taken at milestones (a proposed promotion, a report).

Alongside each score, the benchmark members the agent trained against (from its record), so an overlap between training and the ruler is visible.

## Changing the pool

Set once, when a game's benchmark is written. Later it changes only by a promotion a person approves:

```
uv run benchmark --game <game> propose                                         # by the harness's rules: what a promotion would add and retire, and why; writes nothing
uv run benchmark --game <game> promote --add <agent> [...] [--retire <member> ...]   # the person's approval: writes the next version
```

- **`propose`** applies the rules in the game's harness (`packages/train/config/research/<game>.toml`) to its study's log: a promotion of a population's pool is due when that population's kept best has a mean above `promote-at` (the pool no longer tells agents apart); it would add the kept agents of the population the pool's members belong to (the other side's, or a symmetric game's own) that are at least as strong as the pool's strongest member, both measured as agents of that population (no member clearly above them, beyond noise), and retire only members every agent of the population measured on the version beats beyond noise. It shows the candidates' scores, including on fresh seeds, and the `promote` command that would approve it. The outer loop writes the same proposal to `training/research/<game>/proposal.txt`.
- **`promote`** writes the next version beside the current one (an agent joins the pools of the population it plays against), and measures each population's kept best on it, so their history carries on. Scores compare only within a version. The study measures on the new version once the person sets `benchmark = <n>` in its harness, which stays theirs to write.
- **Older strong members stay:** with self-play, a new champion can beat the last one and lose to an older one; keeping strong members keeps the ruler from following such a circle.

The research loop never writes a benchmark; it measures with it, and its outer loop may only propose.

## The first benchmarks

- Letters from Whitechapel (`whitechapel/v1.toml`): the police against fast4's, fast3's and fast1's Jack picks (`training/leagues/<league>/deploy/jack.pt`) and `evasive`; Jack against their police picks and `heuristic`; 200 games a member, whole games.
- Connect Four (`connect_four/v1.toml`): `random` and `greedy`, 200 games a member, to be promoted from as stronger agents appear.
