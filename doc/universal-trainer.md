# The universal trainer

A design to build: a system that does what a reinforcement-learning research team does for a game. It trains, checks by playing games whether a player got better, works out why or why not, decides what to try next, and repeats, until it has the strongest players it can make with its compute. It is for turn-based games of two sides, symmetric (both sides play by the same rules, as in chess) or asymmetric (each side has its own pieces, moves and goal). It builds on the framework's league ([the learning design](rl-review.md)) and its measurements ([Reading a league](diagnostics.md)).

It is designed in phases, each approved before the next: the product, the architecture, the program design, then vertical slices.

## 1. Product (approved)

**The pain.** A generation of training finishes, and nothing happens until a person comes back and asks how it went. Then the results are gathered by hand from logs and reports, someone works out why the players are or aren't getting better, a change is decided, made by hand, the training stopped and restarted, and someone checks the new settings took. Meanwhile the training ran for hours on a setup already known not to work, or sat idle. Progress happens only while a person is there to push it.

**Who feels it:**
- **the owner of a game's training,** who wants the best players and shouldn't have to keep the experiments moving;
- **someone bringing a new game,** who wants strong players without knowing how the training works.

**Success, three months after it's built:**
- **A game whose training has stalled:** left alone, it makes players clearly stronger than the best so far, each side measured against its own fixed opponents.
- **A new game:** from the opening questions, within a week of computing and without asking anyone, players that beat every computer player the game comes with, and a known outside player where there is one.
- **About 30 minutes a week of a person's time,** reading the summary and answering the questions waiting.
- **Never idle, never on a setup known to be stuck:** each generation's next step is decided within an hour of its end.
- **It doesn't fool itself:** no decision rests on a difference within the noise, and no idea already shown not to work is tried again.

**How the training runs.** After each generation it stops and waits for its next step. Often that is "carry on unchanged", when the players still get better from one generation to the next; otherwise a change of the training settings, the training budgets or a network's shape (a new shape first relearns the basics in a warm-up).

**What a person sees.** The framework's reports stay as they are (the summary and its verdict, the standings, the runs' diagnoses, the plots). On top of them, after each generation, one note:

```
<league> · generation <n> done · stopped, waiting for its next step

Did either side get better? (each against its own fixed opponents)
  <side A>:  <rate> [<low>, <high>]; best so far: <rate>    → better / level / worse
  <side B>:  <rate> [<low>, <high>]; best so far: <rate>    → better / level / worse
  verdict:   still learning / stalling                      (the summary's)

What it found                                                (the runs' diagnoses)
  <what the readings say, in a line each, and what they point to>

Decision
  change:   <what changes, or "carry on unchanged">
  expects:  <the readings that would show it worked, and by when>
  gives up: <when it stops trying this, and what comes next in line>
  applied:  <confirmed in the next run's settings>; generation <n+1> started

Waiting for you (<k>)
  <a question, its evidence, and what happens if it gets no answer>

Ideas tried: <count> · worked · didn't help · being tested · waiting for you
```

So three things are new for a person: **the decision** (what was seen, what changed, what's expected, when it gives up), **the questions waiting**, each with what happens without an answer, and **the ideas tried**.

**Each side has its own yardstick.** In an asymmetric game a side is measured against fixed players of the other side, so each side's number is compared with itself over time, never with the other side's. In a symmetric game one pool of fixed players serves both, played from both seats.

## 2. Architecture (draft, being agreed)

What follows is the first draft; the architecture phase settles it.

### Principles

- **Human plus agent.** LLMs can write code, but they can't yet decide well what should be built. So the human decides what *can* be built and tried (the hypothesis families, the extension points of the code, the tools), and the agents decide what to try within them.
- **Components are roles, not implementations.** Each has a job and a contract (what it reads, what it posts). Whether fixed code, one LLM, a group of LLMs or a human fills a role is a detail that can change over time.
- **Never wait for a human.** The human may answer and steer, but the system can't count on them being there.
- **Every decision rests on an evaluation,** judged by the trainer's noise rule (two standard errors), never on training rewards or a single run.
- **Everything is recorded:** what was tried, why, what it cost, and what came of it.

### Scope, for now

- **Turn-based games of two sides, where one side's win is the other's loss** (two-player zero-sum), symmetric or asymmetric.
  - **Asymmetric:** each side has its own population and networks, as the league does today.
  - **Symmetric:** one population and one network that plays either seat. To build: the game declares itself symmetric.
- **The givens:** a game registered under the `Game` protocol: its environment (observations, the legal-action mask, the rules, the outcome), and optionally scripted bots, shapers and action kinds. The rules are fixed: nothing in the system changes them.
- **Not yet:** more than two players, or games that aren't zero-sum: they need other equilibria than the league's Nash mixes.

### The workflow

One turn of the loop is one generation. The components talk through a channel rather than calling each other, so each acts when something it needs arrives.

```
   ┌─────────────────────────────── the channel ───────────────────────────────┐
   │ lifecycle events · evaluations · diagnoses · decisions · applied changes · │
   │ questions and answers                                                     │
   └──▲──────────▲───────────▲──────────────▲──────────────────▲────────────▲──┘
      │          │           │              │                  │            │
   League ─► Evaluate ─► Diagnose ─► Hypothesis ──────────► Apply ─► League ...
   (train)                    ▲          ▲      │                         human
                              └─ Consultant ◄───┘ (asks)                  (async)
```

| Component | Its job | Posts |
|---|---|---|
| **League** | trains one generation with the options it is given, on one machine or a cluster, then stops and waits | lifecycle events |
| **Evaluate** | did a player get better? | a verdict per side |
| **Report** | the league's lifecycle, as events, and a digest per generation | events, the note |
| **Consultant** | answers questions about the league, so no other component reads its storage | answers |
| **Diagnose** | why a side is or isn't improving | the readings, the patterns they match |
| **Hypothesis** | what to try next | a decision |
| **Apply** | makes a decision real, and checks it took | the change, confirmed |
| **Human** | answers questions, approves what only they decide | answers |

**League.** Trains a generation (a warm-up first when a league starts or a network's shape changes), then stops. Where and how it runs (one CPU, one machine, a cluster of GPUs) is hidden behind one interface: start a generation with options, its status, stop.

**Evaluate: the core of the feedback loop.** Every decision rests on whether a player got better.
- **Better than whom:** each side's incumbent (its current best, the deployment pick) against each candidate the generation made.
- **On what:** each side's fixed opponents, which never change, so strength sits on one scale across generations; then the incumbent and the league's current Nash mix.
- **The score and the rule:** the worst case over those opponents; a candidate replaces the incumbent when its score is higher by more than two standard errors, on the same opponents and seeds.
- **Efficiently:** games are played until the answer is clear, by a sequential test (SPRT), so a clear answer costs few games.
- **Its output:** a verdict per side (better, level or worse, with its margin), and strength gained per hour of compute.

**Report.** The league posts what happens to it: league started, warm-up done, run started (with its settings), run evaluated, run done, matches done, generation done (with the summary's verdict), stalled, crashed, budget spent.

**Consultant.** Answers questions such as "a side's main's win rate against the other side's mix, by generation", "who is in each mix now", "which runs ended above their start beyond noise". First as fixed queries over the league's stores; an LLM in front composes them for free questions.

**Diagnose.** The run diagnostics, the probes (can a fresh critic predict the outcome from a position; how close is a copy to its teacher), and the patterns of [Reading a league](diagnostics.md), "From readings to levers", as rules that name the hypothesis families they point to.

**Hypothesis.** After each evaluation and diagnosis: carry on unchanged (most turns), change something (with the readings that would confirm it and a give-up rule), measure first (a probe instead of days of training), branch (with spare capacity), stop a line, or ask the human while carrying on with a safe default. One LLM, a crew or a human: an implementation detail.

| Family | Levers | Readings that point to it | Cheap test first |
|---|---|---|---|
| **Network shapes** | the kind, layers, width, heads; the critic apart from the actor | exploiters gain but mains don't; a bigger fresh critic explains more | network selection on equal experience; the critic probe |
| **Training settings** | learning rate, decisions per update, passes, clip, entropy, γ and λ, budgets; the warm-up's teacher and rounds; the league's roles, pools and evaluation games | runs move the policy a lot and win no more; runs barely move; entropy collapses; the critic explains nothing | population-based training in the league |
| **Reward shapes** | the weights of the game's shapers and event rewards; new ones at the game's extension point | shaping large against the outcome, or varying with play | the critic probe; the game validator |

What makes an experiment efficient, in order: a probe before a run; one change at a time unless two attack the same cause; ranked by expected gain against hours; resume from checkpoints; stop by the give-up rule written before it started.

**Apply.** Options (config keys) at a generation's boundary, then checked in the next run's log. Code changes at the extension points the human defined (a new shaper or event reward in the game's package, a network in the network registry), applied when they pass the automatic gates: lint, the tests, and the game validator (rewards zero-sum, shaping potential-based, a lost game totals negative). Everything else goes to the human: the method, the rules, a new league from scratch, a larger budget.

**The channel and the ledger.** The channel is an append-only log of typed messages, kept with the league. The ledger is one record per decision: hypothesis, change, commit, readings expected and obtained, verdict, compute spent, whether provisional. Read before every decision, it stops the system repeating itself and lets a new session take over.

**The human.** An intake at the start (the game, the budget, the fixed opponents, what the agents may decide alone), then an async queue of questions with defaults, and the note after each generation.

### The tool kit

Designed up front; a tool maker that writes new measurements when a question needs one comes later.

| Tool | The question it answers | Status |
|---|---|---|
| League runner | train a generation with these options, here or on a cluster | built for one machine |
| Matches and showdown | how do these players do against each other | built |
| Fixed-opponent rating | how strong is a side's player on a scale that never moves | partly built (the summary's fixed pool) |
| Sequential evaluation | is this candidate better than the incumbent, in as few games as possible | to build |
| Run diagnostics | did a run move its policy, how, and did its critic know anything | built |
| Critic probe | is the outcome predictable from a position at all | to build |
| Teacher probe | how close is a copy to its teacher, by kind of decision | partly built |
| Network selection | which network shape learns best on equal experience | built |
| Game validator | does a game or a new reward keep the rules: no crash, zero-sum, potential-based shaping | partly built as tests |
| Consultant queries | standings, mixes, curves, ratings over time | partly built |
| Option applier | apply these options at the next boundary, and confirm they're in force | to build |

### Build order, in vertical slices

1. Lifecycle events and the consultant's fixed queries.
2. The evaluation verdict: incumbent against candidate on each side's fixed opponents, with the sequential test.
3. The channel and the ledger.
4. The hypothesis step in advice mode on a live league: it decides and writes the ledger; a person applies.
5. The option applier.
6. The probes and the game validator as commands.
7. Population-based training.
8. Code changes at extension points, behind the gates.
9. Symmetric games, with a small symmetric game for the tests.
10. The cluster backend.
11. The tool maker.

### Open questions

- What runs the agents between turns: a long-lived session woken by the channel, or a fresh one each turn reading the ledger.
- The fixed opponents for a game with no outside player: bots and frozen picks give a fixed scale, but no claim beyond them.
- The budget's unit and caps.
- How far a provisional decision or an ungated code change may run before a person sees it.
