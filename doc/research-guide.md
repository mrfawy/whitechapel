# The research guide

For the research loop's crew, and the person who runs it. What the goal is, what can be tried, how to try it, and how to read what comes back. The tools it names are described in their own documents: [the benchmark](benchmark.md), [the queue](queue.md), [runs and their configs](selectors.md#the-run-config-two-layers), [TensorBoard](tensorboard.md), [traces and probes](telemetry.md).

## The goal

**Find the best way to train each population of a game, within a fixed compute budget** (in training decisions). A population is a side of a two-sided game (Letters from Whitechapel: Jack, the police), or the one player of a symmetric game (Connect Four). For each, the crew delivers the best **recipe** found (a run config: objective, start, opponents, budget, PPO's settings, rewards, network) and the best **agent** that recipe produced, as measured on the game's benchmark.

The crew's jobs are **runs**. Try a recipe, measure the agent it produced, keep it if it is better than the population's best kept agent beyond noise, and decide what to try next from what you saw. The benchmark and how its noise is computed are fixed; everything else is yours to change.

**Leagues are the person's call.** Watching the crew's progress, a person decides when a long self-play league is worth its cost, and runs it with the crew's recipes as its sides' settings and the crew's agents as its bases; the crew carries on from the league's picks.

## What can be tried

**In a run config** (a run trains one side by one objective; every key is in [the run config](selectors.md#the-run-config-two-layers)):

| Lever | Keys |
|---|---|
| how the network learns | `objective`: `ppo` (play and learn from the outcome) or `imitate` (copy a teacher's moves, in DAgger rounds) |
| where it starts | `[<side>] start`: a new network (left out), any checkpoint, or another run's agent (`training/runs/<label>/last.pt`) |
| whom it trains against | `training-opponents`: bots by name and checkpoints, each with a weight (`spec:weight`), one drawn per game |
| how long | `[<side>.ppo] budget` (a ceiling) and `patience` (stop after this many evaluations without a gain beyond noise) |
| PPO's settings | `[<side>.ppo]`: learning rate, rollout size, λ, γ, ... |
| the rewards | `[<side>.rewards] shaper` (a game's registered shapers) and the reward weights |
| the network | `[<side>.actor]`, `[<side>.critic]`: its kind and shape; `auxiliary` heads where the game defines targets |
| what it copies (imitate) | `[<side>.imitate] teacher`, `max-rounds` |

**Beyond configs**, a new bot, shaper, network kind or probe is a class registered by name ([how-to](howto.md)).

## How to try it

Add runs to the [queue](queue.md); runners do the rest. A job is a run config; its label names it and its folder (`training/runs/<label>/`).

- **One change at a time.** Jobs that compare something differ in that one thing and share a `seed`, so they play the same evaluation games.
- **Stronger opponents come from your kept agents.** Every agent you keep can be a training opponent of the next runs (`training-opponents`, by its path): the population's own for a symmetric game, the other side's for a two-sided one. Training against the best kept so far, one run at a time, is how the agents keep improving without a league.
- **A warm-up is a choice, not a step.** To start a run from a copy of a teacher, add an imitate job, then the run that starts from its agent (it waits until the first is done). Whether it is worth it depends on the teacher (below).

## Reading results

| Question | Where | How to read it |
|---|---|---|
| Did it learn? | the run's evaluations (its console lines, `eval/win_rate` in TensorBoard) | a rising curve against its eval opponents; it says why it stopped: "budget spent" or "no progress since N decisions" |
| How did it learn? | TensorBoard: `update/ent_loss/mean` (the policy's entropy), `update/vf_loss/mean` (the critic's error), `training/returns_stat/mean` | entropy falling slowly is healthy; falling fast is a collapse; flat is no learning ([TensorBoard](tensorboard.md)) |
| Is its agent better? | `benchmark <agent> --baseline <kept best>` | a score with its noise, and the difference from the kept best with its noise. **Keep the change only when the difference exceeds its noise.** Look at the worst member too: a gain against one opponent only is a narrow one |
| Why did it play as it did? | its traces, with probes (`probe <name> training/runs/<label>`) | `moved` (how far its policy moved from its start), `agreement` (how often it plays like a given player), `rewards` (outcome against shaping), `critic` (how much of the return its critic explains), `kinds` (its decisions by kind), and the game's own probes |

## Caveats

- **Noise.** An evaluation's total over 300 games is about ±6 points, one opponent's share of it (75 games) about ±11. A difference between two scores is wider than either. Small gaps mean nothing.
- **Training luck.** Two runs with the same settings and different seeds train different agents. A change that wins once by a small margin is worth repeating under another seed before it is relied on.
- **Patience and late bloomers.** Patience stops a run that gains nothing beyond noise for `patience` evaluations in a row; slow, steady progress adds up and keeps a run going, but a run that is flat for a while and then improves can be stopped before it does. When a change is expected to start slowly (a new network, a harder objective), give it a larger `patience` or budget.
- **A run's own evaluation guides it; it doesn't judge it.** Its eval opponents are whatever its config names; only the benchmark compares agents of different jobs.
- **Training against the ruler.** An agent trained against benchmark members can score well against them without playing better in general. The benchmark lists the members an agent trained against beside its score: weigh such a score with that in mind.
- **Warm-ups help only with a teacher worth copying.** An imitate run reports how often its copy agrees with the teacher and both win rates on the same games. A copy that agrees little (near one move in the number of legal moves) learned almost nothing: start from a new network instead. A strong teacher that plays in ways the network can follow (Letters from Whitechapel's police copying the cheater) gives a much better start than nothing.
- **Training only against the latest best can narrow an agent.** Beating one opponent is not playing well in general: mix several kept agents and bots as training opponents, with weights, and read the benchmark's worst member as well as its mean.
- **Symmetric games.** One player plays both seats; its evaluations and scores cover both, half the games each. A draw counts as half a win.
- **Compute.** A run's time is mostly learning on a CPU, and its evaluations play on the CPU; a GPU makes learning several times faster, after which evaluations and collecting games are the larger part.
