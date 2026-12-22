# The universal trainer

A design to build: a system that develops world-class players for a turn-based game, symmetric (chess) or asymmetric (Whitechapel), by running the most efficient experiments it can, with a human mostly off the loop. Nothing here exists yet except where it says so; the pieces it builds on are the league ([the design](rl-review.md)), its measurements ([Reading a league](diagnostics.md)) and the way we have worked through fast4 by hand ([When a side stops learning](stalled-learning.md)).

## The idea: human plus agent

LLMs can write code, but they can't yet decide well what should be built. So the work is split:

- **The agent runs the loop:** it trains, evaluates, diagnoses, forms a hypothesis, changes the options and trains again, generation after generation. Its choices are among the levers that already exist.
- **The human decides what gets built:** a new kind of shaping, a new network family, a new tool. The agent proposes them with its evidence; the human says yes or no, when they have time.

The tools are designed up front, by us, before the system runs. An agent that builds its own tools (a tool maker) is a later step.

## Scope, for now

- **Turn-based games of two sides, where one side's win is the other's loss** (two-player zero-sum), **symmetric or asymmetric.**
  - **Asymmetric** (Whitechapel): each side has its own population and networks, as the league does today.
  - **Symmetric** (chess): one population, one network that plays either seat; matches are played from both seats, and the league's payoff matrix is the symmetric one. To build: the game declares itself symmetric.
- **The givens:** a game registered under the `Game` protocol, with its environment (observations, the legal-action mask, the rules, the outcome), and optionally scripted bots, shapers and action kinds. The rules are fixed: the system never changes them.
- **Not yet:** more than two players, or games that aren't zero-sum: their equilibria need other methods (α-Rank, correlated equilibria).

## The loop

One turn of the loop is one generation of the league.

```
            ┌──────────────────────────── the channel ─────────────────────────────┐
            │  generation done · evaluation ready · diagnosis ready · decision ·    │
            │  question · answer · budget                                           │
            └───▲───────────────▲───────────────▲──────────────────┬───────────▲───┘
                │               │               │                  │           │
          1. Train  ──►   2. Evaluate  ──►  3. Diagnose      4. Hypothesis   the human
          (a generation    (did a player     (why, or why       (the agent):   (async)
           with options)    get better?)      not?)             the next step
                ▲                                                  │
                └──────────────── options for the next generation ─┘
```

### 1. The train step

- **Applies the options** the hypothesis step chose, at a generation's boundary, and checks they are in force (each run records its settings in its log, as we checked by hand for fast4).
- **Runs one generation** of the league: warm-up first if the league is new, then the runs and the matches.
- **Reports** the generation's results to the channel.
- **Runs on one machine or a cluster** behind one interface (start a generation with options, its status, stop at a boundary). On one machine it is today's `make remote-league` on srv; a cluster runs a generation's runs side by side, and several lines of experiments at once.

### 2. The evaluation step: the core of the feedback loop

Every decision rests on one clear question: **did a player get better?** If its answer is noisy or vague, the whole loop chases noise. So:

- **Better than whom:** each side's **incumbent**, the current deployment pick, against each **candidate**, a player the generation made (its mains first).
- **On what:** matches against a **fixed anchor pool** (scripted bots, frozen picks of earlier leagues, and for a game that has them, outside engines at fixed levels), the incumbent, and the league's current Nash mix. The anchors never change, so strength is on one scale across generations and across leagues; ratings inside one league are only relative.
- **The score:** the worst case over those opponents, as the deployment pick is chosen today; for a symmetric game, from both seats.
- **The rule:** a candidate replaces the incumbent when its score is higher by more than two standard errors (the trainer's noise rule), on the same opponents and seeds.
- **Efficiently:** the evaluation plays games until the answer is clear, and stops there: a sequential test (SPRT, as chess engines' testing uses) instead of a fixed number of games. A clear win or loss costs few games; only close calls cost many.
- **Its output** is a verdict per side (better, level or worse, with the margin), the incumbent kept or replaced, and **strength gained per hour of compute**, the measure of an experiment's efficiency.

### 3. The diagnosis step

- **The run diagnostics** (built: `make league-diagnostics`): how far each run moved its policy, entropy, critic loss, how much the critic explains, outcome against shaping, decisions by kind.
- **The probes** (to build as commands; today throwaway scripts): can a fresh critic predict the outcome from a position (is the game readable, or is our critic the limit)? How close is a copy to its teacher? How does a network do on positions where one move is clearly best?
- **The patterns:** the table in [Reading a league](diagnostics.md), "From readings to levers", written as rules the hypothesis step can match: each pattern names the hypothesis families it points to.
- **Its output:** the readings, in one machine-readable file per generation (the summary's verdict, the standings, each run's diagnosis, their noise bars), not text tables.

### 4. The hypothesis step: the agent

After each generation, when the evaluation and the diagnosis are on the channel, the agent reads them with its ledger and chooses the next step:

- **Continue unchanged:** the evaluation says a side is still improving. Most turns should be this.
- **Change options:** the readings point to a cause. The agent writes the hypothesis, the change, the readings that would confirm or refute it, and when it gives up on it (for example: two generations with no gain beyond noise).
- **Test before training:** when a cheap probe can answer the question, run it first (an hour against days).
- **Branch:** with spare capacity (a cluster), try a change on a copy of the league from the same checkpoints, while the main line continues.
- **Stop a line:** its hypotheses are spent and it has stalled.
- **Ask:** a decision that isn't the agent's (below) goes to the human's queue; the agent carries on with the safe default meanwhile.

**The ledger** is the agent's memory: one record per decision, with its hypothesis, the options' difference from the parent, the commit, the readings expected and obtained, the verdict and the compute spent. Read before every decision, it stops the system from repeating itself, lets it learn which families pay in this game, and lets a new agent session continue the last. Today `doc/stalled-learning.md` does this by hand.

### The channel

The components don't call each other: each posts what it finished to a shared channel, and whoever needs it picks it up, as a team's chat room does. The agent wakes when a generation's evaluation and diagnosis are there; the human reads the channel when they like, and answers the questions waiting there.

| Message | From | What it carries |
|---|---|---|
| generation done | train | the generation, its runs and their settings, where its outputs are |
| evaluation ready | evaluate | each side's verdict, the incumbents, strength per hour |
| diagnosis ready | diagnose | the readings file, the probes' answers, the patterns matched |
| decision | agent | the next step, its hypothesis and its ledger entry |
| question / answer | agent / human | a decision for the human, and its answer |
| budget | train | compute spent against the budget |

An append-only log of typed messages, kept with the league (through the ORM, as the registry is), so the whole history of a league can be read back.

## The hypothesis families

| Family | Levers (all config keys today) | Readings that point to it | Cheap test first |
|---|---|---|---|
| **Network shapes** | the kind (gnn, gat, mlp), message-passing layers, width, heads; the critic's shape apart from the actor's | exploiters gain but mains don't; a fresh, bigger critic explains more than the run's | `make network-select` on equal experience (built); the critic probe |
| **Training settings** | learning rate, decisions per update, passes, clip, entropy, γ and λ, budgets; the warm-up's teacher and rounds; the league's roles, pools and evaluation games | runs move the policy a lot and win no more; runs barely move; entropy collapses; the critic explains nothing | population-based training inside the league (below) |
| **Reward shapes** | the weights of the game's shapers and event rewards (the outcome stays as it is) | shaping large against the outcome, or varying with play; a lost game totalling positive | the critic probe on the outcome alone against outcome and shaping; the check that a lost game totals negative |

**Population-based training** (to build) tunes the training settings without separate comparison runs: each learner of the league carries its own settings, a run that gains beyond noise passes its settings on, and one that doesn't is replaced by a changed copy of a better one. The league already trains many runs a generation, so the search comes almost free.

**What makes an experiment efficient**, in the order the agent should weigh it:
1. A probe before a run, when a probe can answer.
2. One change at a time, unless two changes attack the same cause.
3. Ranked by expected gain against hours: the ledger's record of what paid in this game, and in earlier games.
4. Resume from checkpoints, never restart from scratch without a reason.
5. Stop a line by its own give-up rule, written before it started.

## The human: mostly off the loop

- **At the start, an intake:** the game, the compute budget, what success means (the anchors, a target strength if there is one), and what the agent may decide alone. The questions are asked then, while the human is there.
- **Afterwards, an async queue:** the agent never waits for an answer. It queues the question with its evidence and a default, carries on with the default (marking those decisions provisional in the ledger), and picks the answer up when it comes.
- **What the agent decides alone:** any change of options within the budget, continuing, branching, stopping a line, evaluations and probes.
- **What goes to the human:** new code (a shaper, a network family, a change to the method, a new tool), a larger budget, a new league from scratch, and anything touching the rules or the golden games, which the system never changes on its own.
- **A digest per generation:** what was tried, what the evaluation said, what comes next, readable in a minute.

## What exists, and what to build

| Piece | Today | To build |
|---|---|---|
| The game contract | `Game`, `TurnBasedEnv`, registries | a game declares itself symmetric; a validator for a new game (random games never crash, rewards zero-sum, shaping potential-based) |
| Train | the league, warm-up, `make remote-*` on srv | the run interface (one machine or a cluster); options applied at a boundary and checked |
| Evaluate | the deployment pick's worst case, standings, summary verdict | the anchor pool and one scale across leagues; incumbent against candidate; the sequential test; strength per hour |
| Diagnose | `make league-diagnostics`, [Reading a league](diagnostics.md) | the probes as commands; the readings as one machine-readable file; the patterns as rules |
| Hypothesis | by hand (this conversation's way of working) | the agent, its ledger, its decisions |
| Channel | none | the message log and the wake-up on "evaluation ready" |
| Tuning | `make network-select` | population-based training in the league |

**Built in vertical slices**, each useful on its own:
1. **The readings and the evaluation, machine-readable:** one file per generation with the verdicts, standings and diagnoses; incumbent against candidate on a fixed anchor pool.
2. **The ledger and the channel**, filled by the existing league.
3. **The agent in advice mode on a live league:** it reads, proposes the next step and writes the ledger; the human applies it. This tests its judgement before it acts.
4. **The controller:** the agent's choices applied at boundaries, on one machine.
5. **The probes as commands.**
6. **Population-based training.**
7. **Symmetric games**, with a small symmetric game for the tests.
8. **The cluster backend**, for branches and parallel lines.

## Open questions

- **The agent's runtime:** what runs it between generations (a long-lived session woken by the channel, or a fresh one each turn reading the ledger).
- **The anchors for a game with no outside engine,** such as Whitechapel: the scripted bots and frozen picks give a fixed scale, but no claim about strength beyond them.
- **The budget's unit and its caps:** per line, per hypothesis, per day.
