# The universal trainer

A design to build: a system that does what a reinforcement-learning research team does. Given a game, it forms hypotheses, runs the experiments that test them, checks by simulation whether a player got better, and decides what to try next, until it has the strongest players it can make with its compute: for turn-based games, symmetric (chess) or asymmetric (Whitechapel). Nothing here exists yet except where it says so. It builds on the league ([the design](rl-review.md)) and its measurements ([Reading a league](diagnostics.md)).

## 1. Product (approved)

Kept simple and close to what we did by hand on fast4: the same reports, the same steps, done without waiting for a person.

**The pain.** A generation finishes in the night, and nothing happens until someone comes back and asks "check results". Then the results are gathered by hand from logs and reports, someone works out why the players aren't getting better, a change is decided, made by hand, the training stopped and restarted, and someone checks the new settings took. Meanwhile the training ran for hours on a setup already known not to work, or sat idle. Progress happens only while a person is there to push it.

**Who feels it:**
- the owner, who wants the best players for a game and shouldn't have to keep the experiments moving;
- someone bringing a new game, who wants strong players without knowing how the training works.

**Success, three months after it's built:**
- **Whitechapel:** left alone, it makes players clearly stronger than fast4's best, each side measured against its own fixed opponents.
- **A new game:** from the opening questions, within a week of computing and without asking anyone, players that beat every computer player the game comes with, and a known outside player where there is one.
- **About 30 minutes a week of a person's time,** reading the summary and answering the questions waiting.
- **Never idle, never on a setup known to be stuck:** each generation's next step is decided within an hour of its end.
- **It doesn't fool itself:** no decision rests on a difference within the noise, and no idea already shown not to work is tried again.

**How the league runs:** after each generation it stops and waits for its next step. Often that is "carry on unchanged", when the players still get better from one generation to the next; otherwise a change of the training settings, the budgets or a network's shape (a new shape first relearns the basics in a warm-up).

**What a person sees.** The reports stay as they are (the summary and its verdict, the standings, `runs.txt`, the plots). On top of them, after each generation, one note:

```
fast4 · generation 4 done · stopped, waiting for its next step

Did either side get better? (each against its own fixed opponents)
  Jack:    55% [49%, 60%]; generation 1: 53%    → level
  police:  70% [64%, 75%]; generation 1: 75%    → level
  verdict: stalling                              (summary.txt, as today)

What it found                                     (runs.txt, as today)
  police main: changed its mind on 45% of its moves, won no more → it follows luck
  critic: explains about none of the outcome   → a position says little about the result

Decision
  change:   the police learn in smaller steps, from 4 times as many games an update;
            their training budgets doubled to keep enough updates
  expects:  police runs end 7+ points above their start in generation 6
  gives up: after 2 generations with no gain; next in line: the network's shape
  applied:  confirmed in the new run's settings; generation 5 started

Waiting for you (1)
  Try a different network shape for the police (they relearn the basics first, ~6 h)?
  If no answer by the time this idea gives up: keep the current shape and ask again.

Ideas tried: 5 · worked 2 · didn't help 1 · being tested 1 · waiting for you 1  (ideas.txt)
```

So three things are new for a person: **the decision** (what was seen, what changed, what's expected, when it gives up), **the questions waiting**, each with what happens without an answer, and **the ideas tried**.

**Each side has its own yardstick.** In an asymmetric game a side is measured against the other side's fixed players (Whitechapel: Jack against the police pool, the police against the Jack pool), so the two sides' numbers are compared each with itself over time, never with each other. Only a symmetric game has one pool, played from both seats.

The sections below are the first draft of the rest of the design; the architecture phase revises them.

## Why: the bottleneck it removes

Every step of fast4's last weeks waited on a person: a run finished, and nothing happened until someone asked "check results". Each step was done by hand, and each is a component here:

| What we did by hand | The component that does it |
|---|---|
| Asked "check results" when a generation might be done | the league's **lifecycle reports**, and the agents waking on them |
| Read `league.log`, the summary, the standings and TensorBoard over ssh, and added up numbers | the **consultant**, which answers questions about the league |
| Decided a run's ±10 points were too noisy, raised evaluations to 400 games | the **evaluation** step, with its noise rule |
| Found that runs moved the policy a lot and won no more, that the critic explained nothing | the **diagnosis** step |
| Wrote one-off scripts to measure something (`critic_test.py`, `night_test.py`, `agreement.py`, `police_endings.py`) | the **tool maker**; for now, tools designed up front |
| Ranked candidate causes, chose λ 1, per-night rewards, then steadier steps | the **hypothesis** step |
| Edited `league.toml` or the game's rewards, opened a PR, stopped, pushed, set up and resumed srv, checked the run's log for the new settings | the **apply** step |
| Kept `doc/stalled-learning.md` and notes so the next session knew what was tried | the **ledger** |

## Principles

- **Human plus agent.** LLMs can write code, but they can't yet decide well what should be built. So the human decides what *can* be built and tried (the hypothesis families, the extension points of the code, the tools), and the agents decide what to try within them.
- **Components are roles, not implementations.** Each has a job and a contract (what it reads, what it posts). Whether fixed code, one LLM, a group of LLMs or a human fills a role is a detail that can change per component and over time; the rest of the system doesn't notice.
- **Never wait for a human.** The human may answer questions and steer, but the system can't count on them being there.
- **Every decision rests on an evaluation,** judged by the trainer's noise rule (two standard errors), never on training rewards or a single run.
- **Everything is recorded:** what was tried, why, what it cost, and what came of it.

## Scope, for now

- **Turn-based games of two sides, where one side's win is the other's loss** (two-player zero-sum), **symmetric or asymmetric.**
  - **Asymmetric** (Whitechapel): each side has its own population and networks, as the league does today.
  - **Symmetric** (chess): one population and one network that plays either seat, matches played from both seats. To build: the game declares itself symmetric.
- **The givens:** a game registered under the `Game` protocol: its environment (observations, the legal-action mask, the rules, the outcome), and optionally scripted bots, shapers and action kinds. The rules are fixed: nothing in the system changes them.
- **Not yet:** more than two players, or games that aren't zero-sum: they need other equilibria (α-Rank, correlated equilibria) than the league's Nash mixes.

## The workflow

One turn of the loop is usually one generation of the league, but the components talk through a channel rather than calling each other, so any of them can act when something it cares about arrives.

```
   ┌─────────────────────────────────── the channel ───────────────────────────────────┐
   │ lifecycle events · evaluations · diagnoses · decisions · applied changes ·        │
   │ questions and answers                                                             │
   └──▲──────────▲───────────▲──────────────▲──────────────────▲────────────▲──────────┘
      │          │           │              │                  │            │
   League ─► Evaluate ─► Diagnose ─► Hypothesis (a crew) ─► Apply ─► League ...
   (train)                    ▲          ▲      │                              human
                              └─ Consultant ◄───┘  (asks)                      (async)
                                (answers questions about the league)
```

| Component | Its job | Reads | Posts | First implementation |
|---|---|---|---|---|
| **League** | trains generations, however and wherever | the options to run with | lifecycle events | fixed code (built) |
| **Evaluate** | did a player get better? | players to compare | a verdict per side | fixed code |
| **Report** | the league's lifecycle, as events | the league's progress | events, a digest per generation | fixed code |
| **Consultant** | answers questions about the league | the league's stores | answers | fixed queries, and an LLM composing them |
| **Diagnose** | why a side is or isn't improving | the consultant, the tools | a diagnosis | fixed tools, and an LLM reading their patterns |
| **Hypothesis** | what to try next | everything above, the ledger | a decision | an LLM, or a crew of them |
| **Apply** | makes a decision real | the decision | the change, verified | fixed code, and an LLM for code changes |
| **Human** | steers, answers, approves what only they decide | the digest, the questions | answers | a person, async |

### League (train)

- **Trains one generation** with the options it is given: warm-up first if the league is new, then the runs and the matches.
- **Hides where and how:** one CPU, one machine (srv today), or a cluster of GPUs. The rest of the system sees one interface: start a generation with options, its status, stop at a boundary.
- **A cluster also runs branches:** a copy of the league from the same checkpoints, testing a change while the main line continues.

### Evaluate: the core of the feedback loop

Every decision rests on one question: **did a player get better?** If its answer is noisy or vague, the whole loop chases noise.

- **Runs players against each other in games and records the results**, as the league's matches and `make showdown` do today.
- **Better than whom:** each side's **incumbent** (the current deployment pick) against each **candidate** (a player the generation made, its mains first).
- **On what:** each side's **fixed opponents** (scripted bots, frozen picks of earlier leagues, and outside engines at fixed levels for a game that has them): in an asymmetric game the other side's players, in a symmetric one a single pool played from both seats; then the incumbent, and the league's current Nash mix. The fixed opponents never change, so a side's strength sits on one scale across generations and across leagues; ratings inside one league are only relative.
- **The score:** the worst case over those opponents, as the deployment pick is chosen today; for a symmetric game, from both seats.
- **The rule:** a candidate replaces the incumbent when its score is higher by more than two standard errors, on the same opponents and seeds.
- **Efficiently:** games are played until the answer is clear and no further, by a sequential test (SPRT, as chess engines' testing uses). A clear answer costs few games; only close calls cost many.
- **It posts** a verdict per side (better, level or worse, with its margin), the incumbent kept or replaced, and **strength gained per hour of compute**, the measure of an experiment's efficiency.

### Report: the league's lifecycle

The league tells the channel what happens to it, at every level, so nobody has to poll:
- league started, warm-up round done (with its agreement and verdict), warm-up done;
- run started (with its settings), run evaluated (start and end), run done;
- matches done, generation done (with the summary's verdict);
- stalled, crashed, stopped, budget spent.

Each event is small and typed; a **digest per generation** sums them up for a human in a minute.

### Consultant: questions about the league

No other component reads the league's files. They ask the consultant, which knows where and how everything is stored (the registry's database, the run logs, TensorBoard, the diagnoses) and can aggregate it:
- *What is the police main's win rate against Jack's Nash mix, by generation?*
- *Who is in each side's Nash mix now, and with what weight?*
- *Which runs ended above their start beyond noise, in the last three generations?*
- *How did the entropy of the police's runs change since the learning rate went to 1e-4?*

Its first form is a set of fixed queries with clear answers (standings, mixes, a run's curves, a pair's win rate, a rating's history); an LLM in front of them answers free questions by composing them. The storage can then change without the other components noticing.

### Diagnose: troubleshooting

Why is a side improving, or not? Is the policy moving, and in a useful direction?
- **The tools:** the run diagnostics (built: how far each run moved its policy, entropy, critic loss, how much the critic explains, outcome against shaping, decisions by kind), and the probes (to build, below).
- **The patterns:** the table of [Reading a league](diagnostics.md), "From readings to levers", as rules: each pattern names the hypothesis families it points to.
- **It posts** the readings, the patterns they match, and what remains unexplained.

### Hypothesis: what to try next

After each evaluation and diagnosis, it decides the next step:
- **Continue unchanged:** a side is still improving. Most turns should be this.
- **Change something:** the readings point to a cause. It writes the hypothesis, the change, the readings that would confirm or refute it, and its give-up rule (for example: two generations with no gain beyond noise).
- **Measure first:** a probe can answer the question in an hour instead of days of training.
- **Branch:** with spare capacity, test a change beside the main line.
- **Stop a line:** its hypotheses are spent and it has stalled.
- **Ask the human:** a decision outside what the agents may decide; meanwhile it carries on with a safe default, marked provisional.

It can be one LLM, or a **crew**, as a research group's meeting: a proposer per hypothesis family, a sceptic who checks each proposal against the ledger and the noise, and a planner who ranks them by expected gain against compute and picks. One LLM, a crew, a human or a mix is an implementation detail.

**The hypothesis families:**

| Family | Levers | Readings that point to it | Cheap test first |
|---|---|---|---|
| **Network shapes** | the kind (gnn, gat, mlp), message-passing layers, width, heads; the critic's shape apart from the actor's (config) | exploiters gain but mains don't; a fresh, bigger critic explains more than the run's | `make network-select` on equal experience (built); the critic probe |
| **Training settings** | learning rate, decisions per update, passes, clip, entropy, γ and λ, budgets; the warm-up's teacher and rounds; the league's roles, pools and evaluation games (config) | runs move the policy a lot and win no more; runs barely move; entropy collapses; the critic explains nothing | population-based training in the league |
| **Reward shapes** | the weights of the game's shapers and event rewards (config); new shapers or event rewards (code, at the game's extension point) | shaping large against the outcome, or varying with play | the critic probe on the outcome alone against outcome and shaping; the game validator |

**What makes an experiment efficient**, in order:
1. A probe before a run, when a probe can answer.
2. One change at a time, unless two changes attack the same cause.
3. Ranked by expected gain against hours: the ledger's record of what paid in this game and in earlier ones.
4. Resume from checkpoints; never restart from scratch without a reason.
5. Stop a line by its own give-up rule, written before it started.

**Population-based training** (to build) tunes the training settings without comparison runs: each learner carries its own settings; a run that gains beyond noise passes its settings on, one that doesn't is replaced by a changed copy of a better one.

### Apply: making a decision real

- **Options:** config keys (training settings, network shapes, reward weights). Applied at a generation's boundary (or a run's), then checked: the next run's log must record the new settings.
- **Code changes, at extension points the human defined:** a new shaper or event reward in the game's package, a network registered in the network registry. Written by an LLM, and applied only when they pass the automatic gates: the repository's lint and tests, and the game validator (rewards zero-sum, shaping potential-based, a lost game totals negative). The human sees them in the digest and can revert them later; they don't wait for a review.
- **Everything else goes to the human:** a change to the method (PPO, the league), a new kind of tool, the rules or the golden games, a new league from scratch, a larger budget.

### The channel and the ledger

- **The channel:** an append-only log of typed messages, kept with the league (through the ORM, as the registry is). Each component posts what it finished; each wakes on what it needs. The hypothesis step wakes when a generation's evaluation and diagnosis are both in, and the human reads it when they like.
- **The ledger:** one record per decision: the hypothesis, the change (its difference from the parent options, and the commit), the readings expected and obtained, the verdict, the compute spent, and whether it was provisional. Read before every decision, it stops the system repeating itself, shows which families pay in this game, and lets a new session take over from the last.

### The human

- **At the start, an intake,** while they are there: the game, the compute budget, what success means (the anchors, a target strength if there is one), and what the agents may decide alone.
- **Afterwards, a queue:** questions wait with their evidence and a default; the system carries on with the default and takes the answer when it comes.
- **A digest per generation:** what was tried, what the evaluation said, what comes next.

## The tool kit

The tools the components use. The tool maker, which writes new ones when a question needs a measurement nobody built (as the one-off scripts of the last weeks did), comes later; for now the tools are designed up front:

| Tool | The question it answers | Status |
|---|---|---|
| League runner | train a generation with these options, here or on a cluster | built for one machine (`make league`, `make remote-league`) |
| Matches and showdown | how do these players do against each other | built (the league's matches, `make showdown`) |
| Anchor rating | how strong is a player on a scale that never moves | to build |
| Sequential evaluation | is this candidate better than the incumbent, in as few games as possible | to build |
| Run diagnostics | did a run move its policy, how, and did its critic know anything | built (`make league-diagnostics`) |
| Critic probe | can a fresh critic predict the outcome from a position: is the game readable, or is our critic the limit | a one-off script; to build as a command |
| Teacher probe | how close is a copy to its teacher, by kind of decision | partly built (the warm-up's agreement); to build |
| Network selection | which network shape learns best on equal experience | built (`make network-select`) |
| Game validator | does a new game, or a new reward, keep the rules: no crash, zero-sum, potential-based shaping, a lost game totals negative | partly built as tests; to build as a command |
| Consultant queries | standings, mixes, curves, ratings over time | partly built (standings, report); to build as queries |
| Option applier | apply these options at the next boundary, and confirm they're in force | by hand today; to build |

## What to build, in vertical slices

Each slice is useful on its own:
1. **Lifecycle events and the consultant's fixed queries**, on the existing league: nobody polls or greps any more.
2. **The evaluation verdict:** incumbent against candidate on a fixed anchor pool, with the sequential test.
3. **The channel and the ledger.**
4. **The hypothesis step in advice mode, on a live league:** it reads, decides and writes the ledger; a human applies its decisions. This tests its judgement before it acts.
5. **The option applier:** its decisions applied at boundaries, on one machine.
6. **The probes and the game validator as commands.**
7. **Population-based training.**
8. **Code changes at extension points,** behind the gates.
9. **Symmetric games,** with a small symmetric game for the tests.
10. **The cluster backend,** for branches and parallel lines.
11. **The tool maker.**

## Open questions

- **What runs the agents between turns:** a long-lived session woken by the channel, or a fresh one each turn that reads the ledger.
- **The anchors for a game with no outside engine,** such as Whitechapel: the bots and frozen picks give a fixed scale, but no claim about strength beyond them.
- **The budget's unit and its caps:** per line, per hypothesis, per day.
- **Reverting:** how far a provisional decision, or an ungated code change, may run before the human sees it.
