# The research guide

For the research loop's crew, and the person who runs it. What the goal is, what is fixed and what can be tried, how to try it, and how to read what comes back. The tools it names are described in their own documents: [the benchmark](benchmark.md), [the queue](queue.md), [runs and their configs](selectors.md#the-run-config-two-layers), [TensorBoard](tensorboard.md), [traces and probes](telemetry.md).

## The goal

**Find the best way to train each population of a game, within a fixed compute budget** (in training decisions). A population is a side of a two-sided game (Letters from Whitechapel: Jack, the police), or the one player of a symmetric game (Connect Four). For each, the crew delivers the best **recipe** found (a run config: objective, start, opponents, PPO's settings, rewards, network) and the best **agent** that recipe produced, as measured on the game's benchmark.

The crew's work is thinking: reading results and the log, and deciding what to try next. Everything that runs, measures, keeps, discards or changes the ruler is a script with its settings in one place, so the system evolves on its own, in a way that can be predicted, repeated and built on.

## The harness: what is fixed

A game's harness is one file, `research/<game>.toml`, written by the person and not changed by the crew. It holds:

| Fixed | What |
|---|---|
| the game | its rules, its outcome reward and its metric (who won) |
| the ruler | the benchmark and its version, the evaluation, how noise is computed |
| the run's length | every run's `budget`, `patience`, `eval-every` and `eval-games`: the same for every run, moderate to large, so slow learners can show themselves and results are comparable. Counted in decisions, so comparable across machines too |
| the keep rule | below |
| the total budget | what the loop may spend, in training decisions |
| the outer loop's rules | when a league starts, how its picks are taken, when a promotion is proposed (below) |

The queue refuses a crew job whose run settings differ from the harness's.

## What can be tried

**In a run config** (every key in [the run config](selectors.md#the-run-config-two-layers), but the harness's):

| Lever | Keys |
|---|---|
| how the network learns | `objective`: `ppo` (play and learn from the outcome) or `imitate` (copy a teacher's moves, in DAgger rounds) |
| where it starts | `[<side>] start`: a new network (left out), any checkpoint, or another run's agent (`training/runs/<label>/last.pt`) |
| whom it trains against | `training-opponents`: bots by name and checkpoints, each with a weight (`spec:weight`), one drawn per game |
| PPO's settings | `[<side>.ppo]`: learning rate, rollout size, λ, γ, ... (not the harness's length keys) |
| the shaping | `[<side>.rewards] shaper` (a game's registered shapers) and the shaping weights |
| the network | `[<side>.actor]`, `[<side>.critic]`: its kind and shape; `auxiliary` heads where the game defines targets |
| what it copies (imitate) | `[<side>.imitate] teacher`, `max-rounds` |

**In code**, only plug-ins: a new bot, shaper, network kind or probe, a class registered by name ([how-to](howto.md)). A new shaper must pass the check that shaping adds up to zero over each stretch of play, so it can move reward earlier but never change who is paid for winning. Code changes go on the research branch as their own commit, before the job that uses them; a job records the commit it ran on. A discarded job's commit is reverted; a kept one's stays, so the code the kept agents need is always there. The game's rules, its outcome reward, the evaluation, the benchmark, the queue and the scripts are never edited.

## How to try it

Add runs to the [queue](queue.md); runners do the rest. A job is a run config; its label names it and its folder (`training/runs/<label>/`).

- **One change at a time,** from a kept recipe: the latest best, or any earlier kept recipe in the log (to explore away from where the best has led). Jobs that compare something share a `seed`, so they play the same evaluation games.
- **Stronger opponents come from kept agents.** Every kept agent can be a training opponent of the next runs (`training-opponents`, by its path): the population's own for a symmetric game, the other side's for a two-sided one. Training against the best kept so far, one run at a time, is how the agents keep improving without a league.
- **A warm-up is a choice, not a step.** To start a run from a copy of a teacher, add an imitate job, then the run that starts from its agent (it waits until the first is done). Whether it is worth it depends on the teacher (below).

## Keeping and the log

When a run finishes, its agent (its `last.pt`) is measured on the benchmark and compared with its population's kept best: **kept if its score exceeds the kept best's beyond the difference's noise, discarded otherwise.** The rule is a script; the crew proposes, it decides.

Every attempt goes into the log (`queue log`): its population, the recipe it started from, what it changed, the commit it ran on, its score with noise, the difference from the kept best, kept or discarded. The kept attempts form each population's line of progress; the log is what the crew reads to decide what to try next.

## Reading results

| Question | Where | How to read it |
|---|---|---|
| Was it kept? | `queue log` | its score, the difference from the kept best with its noise, and the decision |
| Did it learn? | the run's evaluations (its console lines, `eval/win_rate` in TensorBoard) | a rising curve against its eval opponents; it says why it stopped: "budget spent" or "no progress since N decisions" |
| How did it learn? | TensorBoard: `update/ent_loss/mean` (the policy's entropy), `update/vf_loss/mean` (the critic's error), `training/returns_stat/mean` | entropy falling slowly is healthy; falling fast is a collapse; flat is no learning ([TensorBoard](tensorboard.md)) |
| How good is its agent, and where? | `benchmark <agent>` | the mean over the pool with its noise, its worst member, each member's rate: a gain against one opponent only is a narrow one |
| Why did it play as it did? | its traces, with probes (`probe <name> training/runs/<label>`) | `moved` (how far its policy moved from its start), `agreement` (how often it plays like a given player), `rewards` (outcome against shaping), `critic` (how much of the return its critic explains), `kinds` (its decisions by kind), and the game's own probes |

## The outer loop

Scripted, with its rules in the harness; it needs no judgment:

1. **A league** starts when a population's kept best has not improved for a set number of attempts (or a set share of the budget): its sides take the kept recipes as their settings and the kept agents as their bases, for a set number of generations.
2. **Its pick** is measured on the benchmark and kept if it beats the kept best, by the same rule; the crew carries on from it.
3. **A promotion is proposed** when the kept best scores above a set mean on the benchmark (the pool no longer tells agents apart): the members it would add (agents at least as strong as the strongest member of their side's pool, and kept) and those it would retire (members every measured agent beats). It writes nothing: **a person approves it**, and only then is the next version written. Older strong members stay, so the ruler can't drift in a circle with self-play.

## Caveats

- **Noise.** An evaluation's total over 300 games is about ±6 points, one opponent's share of it (75 games) about ±11. A difference between two scores is wider than either. Small gaps mean nothing.
- **Training luck.** Two runs with the same settings and different seeds train different agents. A change kept by a small margin is worth repeating under another seed before it is built on.
- **Late bloomers.** Patience stops a run that gains nothing beyond noise for `patience` evaluations in a row; slow, steady progress adds up and keeps a run going, but a run that is flat for a while and then improves can be stopped before it does. The harness's run length is chosen with that in mind; it is the same for every run.
- **Selecting on the ruler.** Every keep decision uses the benchmark's games, and hundreds of decisions can select agents for those games. At each milestone (a proposed promotion, a report), the kept best is also measured on fresh seeds, against the same members: a gain that holds there is real.
- **A run's own evaluation guides it; it doesn't judge it.** Its eval opponents are whatever its config names; only the benchmark compares agents of different jobs.
- **Training against the ruler.** An agent trained against benchmark members can score well against them without playing better in general. The benchmark lists the members an agent trained against beside its score.
- **Warm-ups help only with a teacher worth copying.** An imitate run reports how often its copy agrees with the teacher and both win rates on the same games. A copy that agrees little (near one move in the number of legal moves) learned almost nothing: start from a new network instead. A strong teacher that plays in ways the network can follow (Letters from Whitechapel's police copying the cheater) gives a much better start than nothing.
- **Training only against the latest best can narrow an agent.** Mix several kept agents and bots as training opponents, with weights, and read the benchmark's worst member as well as its mean.
- **Symmetric games.** One player plays both seats; its evaluations and scores cover both, half the games each. A draw counts as half a win.
- **Compute.** A run's time is mostly learning on a CPU, and its evaluations play on the CPU; a GPU makes learning several times faster, after which evaluations and collecting games are the larger part.
