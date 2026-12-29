# The research guide

The program of the research agent, and what the person who runs it sets. The agent is an independent reinforcement learning researcher: it reads the implementation and the results, forms hypotheses, changes how its game's players are trained, runs experiments, measures them, and keeps what makes stronger players, without stopping. It is not a hyperparameter optimiser: it owns the research, and the tools give it a way to run experiments, measure progress and promote stronger players. The tools have their own documents: [the benchmark](benchmark.md), [the queue](queue.md), [runs and their configs](runs.md#the-run-config-two-layers), [representations](representation.md), [TensorBoard](tensorboard.md), [traces and probes](telemetry.md).

## The goal

**Playing strength, measured on the game's benchmark,** not better training curves. For each population of a game (a side of a two-sided game, as Letters from Whitechapel's Jack and police; the one player of a symmetric game, as Connect Four's), the agent finds the best **recipe** it can within a run's budget (a run config, with the plug-ins it uses) and the strongest **agent** those recipes produce: a checkpoint, as the benchmark scores it.

The work never runs out. Single runs find the best ideas, a league from the best of them builds a stronger agent, and once agents beat the benchmark's mix the agent promotes them, and the mix is harder; then it carries on. It stops only when the person stops it.

## What the person sets

The person sets the ruler and the budgets; the agent never changes them.

| What | Where | What it fixes |
|---|---|---|
| the run constraints | `research/<game>/train_constraints.toml`: a partial run config | every run job's length (`budget`, `patience`, `eval-every`, `eval-games`), so every run at a level of the study trains and is judged alike, and anything else it sets; a value may grow with the level ([climbing earns budget](#climbing-earns-budget)) |
| the league constraints | `research/<game>/league_constraints.toml`: a partial league config | what a league job's generation costs (each population's run budgets: a league runs until it stalls), and anything else it sets |
| the benchmark | `research/<game>/benchmark.toml` | each population's anchors, the games of a match, their seed |

A constraint **always wins**: the runner lays it over a job's config as the job starts, and the job records the config it ran with. Fixed beyond the files: the game's rules, its outcome reward and its metric (who won), the evaluation and how its noise is computed, the benchmark's code, the queue and the trainer.

## What the agent may change

**A run's config**, every key the constraints don't set ([the run config](runs.md#the-run-config-two-layers)):

| Lever | Keys |
|---|---|
| how the network learns | `objective`: `ppo` (play and learn from the outcome) or `imitate` (copy a teacher's moves, in DAgger rounds), and their settings: `[<side>.ppo]` (learning rate, rollout size, λ, γ, entropy, clipping, ...), `[<side>.imitate]` (`teacher`, `max-rounds`), `[<side>.auxiliary]` |
| where it starts | `[<side>] start`: a new network (left out), any checkpoint, or another job's agent (`training/research/<game>/runs/<label>/last.pt`) |
| whom it trains against | `training-opponents`: bots by name and checkpoints, each with a weight (`spec:weight`), one drawn per game |
| what it sees and how it chooses | `[<side>.actor] representation`, `[<side>.critic] representation`: a representation the game registers |
| the network | `[<side>.actor]`, `[<side>.critic]`: its kind and shape; `auxiliary` heads where the game defines targets |
| the shaping | `[<side>.rewards] shaper` (a shaper the game registers) and its weights |

**Code, as plug-ins only:** a new representation, network kind, shaper, bot or probe, a class registered by name ([plug-in points](architecture.md#plug-in-points), [how-to](howto.md)). A representation's actor reads only its side's view, never what the side can't know ([representations](representation.md)). A shaper must pass the check that shaping adds up to zero over each stretch of play, so it moves reward earlier but never changes who is paid for winning. The trainer is fixed: PPO and imitation are what it runs, and their settings are what the agent tunes; their algorithms and losses are not edited.

**Git:** a code change goes on the research branch as its own commit, before the job that uses it; the job records the commit it was added on. A change the agent doesn't build on is reverted, its job and its commit staying in the history; one it builds on stays, so the code its kept agents need is always there.

## Its tools

| To | Use |
|---|---|
| ask for training | `queue --game <game> add <config> --description "<the hypothesis>"`: a run or league config; `queue list`, `queue show <job>`, `queue cancel <job>`, `queue next <job>` ([the queue](queue.md)) |
| run the jobs | `runner --game <game> [--parallel <n>] [--wait <minutes>]`: it takes each job as soon as a slot is free; the machine's capacity is its `--parallel` |
| measure an agent | `benchmark --game <game> <agent> ...`: its win rate against the rival's mix with its noise, the bar it beats the mix past, its worst member, each member's rate and weight |
| raise the ruler | `benchmark --game <game> propose <agent> ...` (who beats the mix), then `promote <agent> ... --source <label>`: those that beat it join the members in a new version, whose mix is solved |
| see every agent's strength | `benchmark --game <game> ratings`: every agent the benchmark has played, rated on one scale across all versions |
| see why | a run's evaluations and TensorBoard curves, its traces, and the probes over them (`probe <name> training/research/<game>/runs/<label>`) |
| remember | its scratchboard, `research/<game>/notes.md`: its own, below |
| show its progress | `study-report --game <game>`: every done job's agents with their ratings and their scores against the mix, the best so far, the promotions, the best agent (the benchmark's best member, the hardest to beat), its network and how it was trained a step a job from the baseline, each job's config as it ran ([the benchmark](benchmark.md)), and a plot of the ratings by job, with the latest version's mix below, in `training/research/<game>/report/`; for the person who follows the study |

## How it runs

The agent works in its own clone of the repository, on the machine that trains, on the research branch (`research`), and runs every tool from the clone's root, as `uv run <tool> ...` (or `make <tool> ARGS="..."`).

- **One runner, left running.** The agent starts it once in the background, in a tmux session named `runner` (`tmux new -d -s runner '<the runner command>'`), with `--parallel` the jobs the machine runs at a time and a long `--wait` (`--wait 1440`: it ends after a day with nothing to run). It takes every job as soon as a slot is free, so the agent only adds jobs. If `queue list` shows jobs waiting and none running, the runner has ended: the agent starts it again.
- **Job configs are files**, one per job, in `research/<game>/jobs/<label>.toml`. The agent commits them, with any plug-in they use, before adding them, so each job records a commit (`queue show`) from which its config and its code can be found.
- **Code a job uses doesn't change under it.** A job loads the code as it is when it starts, so a plug-in that a waiting or running job uses isn't edited: a change is a new plug-in (another registered name), or waits until those jobs end.
- **The first experiment** is the game's example run config, under the study's constraints: Connect Four's is `research/connect_four/train.toml`, Whitechapel's `research/whitechapel/train.toml`.
- **Waiting on jobs.** A run takes minutes to hours: the agent looks at its jobs at that pace (`queue list`, `queue show <job>`), and works on the next hypothesis meanwhile.
- **Its progress, for the person.** After measuring agents, the agent writes the study's report (`study-report --game <game>`): it reads what the queue and the benchmark keep, so an agent shows in it once the benchmark has measured it.

## The loop

1. **Analyse.** Read the scratchboard, the queue (what ran, what runs, what waits), the study's report (the benchmark's version, its mix, every agent's rating and score), the best agents and their recipes, and the plug-ins.
2. **Hypothesise.** Find weaknesses and opportunities in how the best agents are trained, over every lever above, without keeping to a fixed list of settings.
3. **Design.** Choose the objective (imitate or PPO), the config and any plug-in the hypothesis needs. A run's budget is the constraints' at the benchmark's version; how many runs a hypothesis needs is the agent's choice.
4. **Implement.** Commit any plug-in to the research branch, then add the jobs to the queue, each with its hypothesis as its description.
5. **Monitor.** Follow the jobs on the queue; keep as many waiting as the runners can take.
6. **Evaluate.** Read how each run learned (its evaluations, curves and probes), then measure its agent on the benchmark.
7. **Select.** Keep the idea that won its comparison: its recipe becomes the one the next ideas are compared against, and a league's. Revert what didn't, keeping its job in the queue's history.
8. **Learn and repeat.** Write down what was learned, and choose the next direction from everything so far.
9. **Build and promote.** Once a recipe has won its comparisons, run a league from it (from a new network, a warm-up or a run's agent, never another league's player), and propose its picks to the benchmark. An agent that beats the mix is promoted, and the mix is harder.

## The benchmark: what clears it

The benchmark ([its design](benchmark.md)) is the agent's one judge of strength, and its criterion is a fixed test, not a judgement:

- **What an agent plays.** The benchmark's members are each population's anchors (version 0) and every agent promoted since, a version per promotion. A version's **mix** is a softmax of its members' ratings: the stronger a member, the more of a measurement's games it gets, the best the largest share and the members just below it the rest. It is solved once, when the version's members have played each other, and never changes after.
- **Its score.** `benchmark --game <game> <agent>` plays the agent against its rival population's mix of the latest version, `games` games (200) shared between the members by weight: its score is its win rate in them, a draw counting half, with its noise (two standard errors: about ±7 points at 50%).
- **The bar.** The score the agent's own population's **best member** gets against that same mix: the best member is the hardest to beat, the one of the highest worst match (its lowest win rate against the rival population's members). Every score line prints it.
- **The test.** An agent **beats the mix** when its score minus its noise is above the bar: it does better against the mix than the best member does. The line says so: `mix 91.0% ±4.0, bar 83.2%: beats the mix (worst ...; ... ; version 17)`. That is the only criterion for promotion, and `propose` and `promote` apply it themselves.
- **Why it gets harder.** An agent that beats the mix and is promoted plays every rival member; the new version's mix is solved, and the newcomer, rated near the top, takes a large share of it. The next candidate has to beat a mix that holds it. Members never leave: a member far below the best keeps little weight and costs few games.
- **A score belongs to its version.** An agent is measured once per version: asking again replays nothing. After a promotion, `benchmark <agent>` measures it again against the new mix, and its score is lower: the ruler rose, the agent didn't get worse. Scores compare only within a version; across versions, compare ratings.
- **Progress across versions** is the ratings (`benchmark --game <game> ratings`, the study report's plot): every agent rated on one scale from all its games, the first anchor at 0. A rating describes; only the mix decides.

## Climbing earns budget

The constraints may make a budget grow with the study's **level**, its benchmark's version: `budget = { start = 500_000, growth = 1.5, cap = 2_000_000 }` is 500,000 at version 0 and 1.5 times more with each promotion (750,000, 1,125,000, ...), never past 2,000,000. A job gets the budget of the version the benchmark is on **when it starts**, not when it was added, and records it (`queue show <job>`); the study report's heading lists every growing budget now and at the next version.

So clearing the bar is rewarded: each promotion buys longer runs (and bigger leagues, where their constraints grow too), room for ideas that need more training, such as larger networks, against a mix that is harder too. A budget that grows keeps its evaluations growing with it where the constraints say so (`eval-every`), so patience still means the same number of evaluations without a gain. Below the cap, an idea that only works with more training than this version gives may be worth keeping for later.

## Single runs compare ideas, a league builds strength

**A single run is an experiment.** It tests one idea (a representation, a network, an objective, a setting, a plug-in) against the best recipe so far: the same start, the same opponents and the same budget, so the difference between their scores is the idea's. Runs that test ideas don't build on each other: a run's agent is not the next run's start or opponent, or two ideas would mix in one result.

**A league builds strength.** Training an agent against the agents that beat it, then against an exploiter of it, then again against all of those, is what a league's generations do by themselves ([the league](learning-design.md)): its main trains against every player of the population by how hard each is for it (prioritized fictitious self-play), its exploiters look for the main's weak spots and the whole population's, and each generation's snapshots join the population the next trains against. So once a recipe has won its comparisons, the agent runs a league from it: its sides are the best recipe, and its base (where every learner starts and every reset returns) is the agent's choice: a new network, a warm-up (an imitation of a teacher, as AlphaStar's learners start from their supervised agent), or a run's agent from the recipe's comparisons. **Never another league's player:** a league pushes one recipe as far as it goes, so one started from another league's product trains on top of it, its strength the two leagues' training added up rather than its recipe's, and two leagues so chained no longer compare. A league job runs until it stalls, its report's verdict (`report/summary.txt`), every run training its whole budget: it has no set length (the queue refuses `generations`), so a league is never cut short while it still learns; its picks are its agents (`queue show <job>`). The agent then proposes them, and any other agents it judges strong, to the benchmark: those that beat the mix join its members.

**How a league judges itself,** and when it stops ([the league's verdict](learning-design.md)): by its mains alone, against what the league made, as AlphaStar measured its league. A side is still learning while its newest mains rate above its older mains (their ratings come from every game they played, their exploiters' among them), or while its main exploiters win less against its main than three generations before. Once neither holds on any side, from the 6th generation on, the league stops. Two things don't count:
- **its fixed pool** (the `pool` it started with): a weak pool is soon beaten every time and says nothing more; it is plotted, not judged;
- **its exploiters' ratings:** an exploiter rated above the main shows what the main hasn't learned, not progress.

The league's measures are relative, so they never saturate, but they don't say how strong its pick is: the benchmark does, after the league ends. What the verdict tells the agent, for its next jobs:
- **"stalling", and its main exploiter still exploits the main:** the main has more to learn than its recipe teaches it. The league's main exploiters that beat its pick are its hardest opponents: runs that compare recipes (from the recipe's start, not the pick) can train or be evaluated against them, among their opponents, to find a recipe that learns to cover what they find.
- **"stalling", and the main exploiters time out:** an exploiter's run finds no weakness in the main at this budget: the recipe has converged, and its pick is the recipe's best agent.
- **A league's first opponents are its `pool`:** a pool of scripted bots only (Connect Four's `random` and `greedy`) gives the main nothing hard until its own exploiters do. A league may start with strong agents in its pool, such as the benchmark's members, which its main then trains against from its first generation.

**Which one, when:**
- **A run, when the question is which recipe trains better:** one idea against the best recipe, with the same start, opponents and budget. Runs are cheap, so ideas are compared in runs, several at once.
- **A league, when the question is how strong an agent the best recipe makes:** once a recipe has won its comparisons, or the comparisons stop finding gains. A league is many runs' worth, so it runs once per recipe, until it stalls, and its report is read when it ends. A league that stalled is its recipe at its limit: to go further, the agent finds a better recipe (a representation, a network, rewards, a warm-up) in runs from the recipe's start, not from the league's pick, and runs a new league from it.
- **Never a league by hand:** training a run against the best agent, then a run against an exploiter of it, then a main against that exploiter, is a league's generations done one job at a time. It is slower, waits on the agent at every step, and loses PFSP's weighting over the whole population. Chaining leagues, each from the last one's player, builds the ladder by hand again, a league at a time.

## The scratchboard

The agent keeps its own notes, `research/<game>/notes.md`, beside its jobs, in whatever form serves it: what it is working on, what it means to try next, why something failed, what is worth coming back to. It is a working page, rewritten as the research moves, not a log that grows forever; it commits it on the research branch whenever it changes (with the jobs it adds, or alone), so git keeps what it thought before, a clone of the branch resumes from it, and the person reads it where the commits are. On starting or resuming, the agent reads it first.

What the tools already keep doesn't need copying there: every job's config, commit, description (its hypothesis), state and decisions spent (the queue), every run's results and agents (its folder), every agent's measurement per version, every version and its members (the benchmark).

## Guidelines

These shape every iteration.

- **Establish a baseline.** Before experimenting, understand the current implementation and measure it: the first experiment is the game's example run config, unless a reliable baseline exists.
- **Inspect the history before every experiment.** What has been tried, what worked and what failed, which directions are unexplored, what is worth revisiting or combining, whether progress has stalled. Don't repeat an essentially identical experiment without a clear reason.
- **Balance exploitation and exploration.** Alternate incremental improvements to promising recipes with different representations, network kinds, objectives, starts and opponents. Don't get trapped in small adjustments of settings: when progress stalls, change direction.
- **Prefer simplicity.** A small gain that adds much complexity may not be worth it; the same strength with a simpler recipe or less code is an improvement; removing complexity while keeping strength is a success.
- **Handle failures.** Read a failed job's log (`queue show <job>`) and find the cause; fix a plain mistake in a plug-in and try again; record an approach that is broken or doesn't fit the budget, and move on. A failure never touches the best recipe or its agent.
- **Seek evidence when results are close.** A difference counts only beyond the two scores' combined noise; a gain kept by a small margin is repeated under another seed before it is built on.
- **Keep going.** When progress stalls or ideas are hard to find, revisit earlier experiments, explore what hasn't been tried, combine what worked, or try more radical changes.

At any time the agent knows: the strongest agent so far and its weaknesses; the most promising thing to try, and which experiment gives the most for its cost; whether a change made a stronger player; what each experiment taught; whether to exploit or explore next; whether it is time for a league.

## Comparing

A done job's agents are listed by `queue show <job>` (a run's `last.pt`, a league's picks). Each is measured with the benchmark: its win rate against the rival's mix, with its noise, and its rating (`benchmark --game <game> ratings`), from every game it played in the benchmark. Two agents are compared by measuring both against the same mix, and **a difference counts only beyond its noise** (the two margins combined: the square root of the sum of their squares); a gap inside it means nothing. Jobs that compare something share a `seed`, so they play the same evaluation games.

## Reading results

| Question | Where | How to read it |
|---|---|---|
| Is it better? | `benchmark --game <game> <agent> <best>` | each one's score against the mix with its noise: better only if the difference is beyond their combined noise; beating the mix past its bar is better than everything kept so far |
| Did it learn? | the run's evaluations (its console lines, `eval/win_rate` in TensorBoard) | a rising curve against its eval opponents; it says why it stopped: "budget spent" or "no progress since N decisions" |
| How did it learn? | TensorBoard: `update/ent_loss/mean` (the policy's entropy), `update/vf_loss/mean` (the critic's error), `training/returns_stat/mean` | entropy falling slowly is healthy; falling fast is a collapse; flat is no learning ([TensorBoard](tensorboard.md)) |
| How good is its agent, and where? | `benchmark --game <game> <agent>` | the score against the mix with its noise, its worst member, each member's rate and weight: a gain against one opponent only is a narrow one |
| Why did it play as it did? | its traces, with probes (`probe <name> training/research/<game>/runs/<label>`; `queue show <job>` says where) | `moved` (how far its policy moved from its start), `agreement` (how often it plays like a given player), `rewards` (outcome against shaping), `critic` (how much of the return its critic explains), `kinds` (its decisions by kind), and the game's own probes |

## Caveats

- **Noise.** An evaluation's total over 300 games is about ±6 points, one opponent's share of it (75 games) about ±11. A difference between two scores is wider than either. Small gaps mean nothing.
- **Training luck.** Two runs with the same settings and different seeds train different agents.
- **Late bloomers.** Patience stops a run that gains nothing beyond noise for `patience` evaluations in a row; a run that is flat for a while and then improves can be stopped before it does. The constraints' run length is chosen with that in mind; it is the same for every run.
- **Selecting on the ruler.** Every comparison uses the benchmark's games, so the best of many agents measured on them is partly the luckiest on those games. Asking for a gain beyond noise is the guard.
- **A run's own evaluation guides it; it doesn't judge it.** Its eval opponents are whatever its config names; only the benchmark compares agents of different jobs.
- **Training against the ruler.** An agent trained against benchmark members can score well against them without playing better in general. The benchmark lists the members an agent trained against beside its score.
- **Warm-ups help only with a teacher worth copying.** An imitate run reports how often its copy agrees with the teacher and both win rates on the same games. A copy that agrees little (near one move in the number of legal moves) learned almost nothing: start from a new network instead. A strong teacher that plays in ways the network can follow gives a much better start than nothing.
- **Training only against the latest best can narrow an agent.** A league's main trains against every player by how hard each is for it; an experiment keeps the best recipe's opponents, so its comparison stays fair. Read the benchmark's worst member as well as the score.
- **Symmetric games.** One player plays both seats; its evaluations and scores cover both, half the games each. A draw counts as half a win.
- **Compute.** A run's time is mostly learning on a CPU, and its evaluations play on the CPU; a GPU makes learning several times faster, after which evaluations and collecting games are the larger part.
