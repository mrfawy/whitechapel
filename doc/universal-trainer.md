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
 ┌──────────────────────────────────── the channel ────────────────────────────────────┐
 │ lifecycle events · verdicts · diagnoses · decisions and tasks · applied changes ·   │
 │ questions and answers                                                               │
 └─────────────────────────────────────────────────────────────────────────────────────┘
     ▲ every component posts to it and reads from it; none calls another

 League ──► Evaluator ──► Diagnostician ──► Hypothesis crew ──┬─► Option applier ───────────────┐
   ▲  │                        │                 │            └─► Reward shaper ─► Shaper verifier ┤
   │  └──► Reporter            └──► Consultant ◄─┘                                               │
   └─────────────────────────────────────────────────────────────────────────────────────────┘
                                                       Human: reads the note, answers questions
```

**The components (agreed).** Each is separate from the start, with a contract (what it reads, what it posts). What fills it can be switched later, one agent for a crew or one machine for a cluster, without the others noticing. For now each is filled with what the framework already has.

| Component | Its job | Reads | Posts | For now |
|---|---|---|---|---|
| **Orchestrator** | moves each turn through its fixed steps, routes the decision's tasks, never decides anything itself | the channel | requests for each step | fixed code: a state machine |
| **League** | trains one generation with the options it is given, then stops and waits | options | lifecycle events | the framework's league, on one machine |
| **Reporter** | the league's lifecycle as events, and the note after each generation | the league's progress, the decision | events, the note | fixed code over the league's log and reports |
| **Consultant** | answers questions about the league, so no other component reads its storage | questions | answers | fixed queries over the registry and reports, an LLM composing them |
| **Evaluator** | did a player get better? | candidates, incumbents | a verdict per side | the summary's measure against each side's fixed opponents, and the deployment pick's worst case |
| **Diagnostician** | why a side is or isn't improving | the consultant, the run diagnostics | readings, the patterns they match | the run diagnostics, read against [Reading a league](diagnostics.md) by an LLM |
| **Hypothesis crew** | what to try next, as tasks for the appliers | verdicts, diagnoses, the ledger | a decision, its tasks | one LLM |
| **Option applier** | changes options at a generation's boundary, and checks they took | an options task | the change, confirmed | the league config, restarted with the existing commands |
| **Reward shaper** | turns a high-level reward task ("weigh this shaper more", "reward getting closer to that goal") into code at the game's shaping extension point | a reward task | a code change, with its tests | an LLM |
| **Shaper verifier** | lets a reward change through only if it keeps the rules | a code change | accepted, or rejected with the rule broken | fixed checks |
| **Network builder** | writes a new network family at the networks' extension point and registers it | a network task | a code change, with its tests | built when first needed: an LLM |
| **Network verifier** | lets a new network family through only if it works | a code change | accepted, or rejected with the reason | built when first needed: fixed checks |
| **Human** | answers questions, approves what only they decide | the note, the questions | answers | a person, async |

**The shaper verifier's rules,** enforced on every reward change:
- **Shaping is potential-based:** each shaper is a potential Φ of the state, paid as γΦ(after) − Φ(before), with Φ = 0 wherever a stretch of play ends (the game's end, and any restart the game declares). So shaping can't change which strategy is best.
- **The outcome stays as it is,** and event rewards stay zero-sum between the sides.
- **A lost game still totals negative for its loser,** whatever the shaping pays.
- **Tests exist and pass:** each new or changed shaper has a test that exercises it against these rules (its potential's range, its sum over a played game), alongside the repository's lint and tests.

**League.** Trains a generation (a warm-up first when a league starts or a network's shape changes), then stops. Where and how it runs (one CPU, one machine, a cluster of GPUs) is hidden behind one interface: start a generation with options, its status, stop.

**Evaluator: the core of the feedback loop.** Every decision rests on whether a player got better.
- **Better than whom:** each side's incumbent (its current best, the deployment pick) against each candidate the generation made.
- **On what:** each side's fixed opponents, which never change, so strength sits on one scale across generations; then the incumbent and the league's current Nash mix.
- **The score and the rule:** the worst case over those opponents; a candidate replaces the incumbent when its score is higher by more than two standard errors, on the same opponents and seeds.
- **Efficiently:** games are played until the answer is clear, by a sequential test (SPRT), so a clear answer costs few games.
- **Its output:** a verdict per side (better, level or worse, with its margin), and strength gained per hour of compute.

**Reporter.** The league posts what happens to it: league started, warm-up done, run started (with its settings), run evaluated, run done, matches done, generation done (with the summary's verdict), stalled, crashed, budget spent.

**Consultant.** Answers questions such as "a side's main's win rate against the other side's mix, by generation", "who is in each mix now", "which runs ended above their start beyond noise". First as fixed queries over the league's stores; an LLM in front composes them for free questions.

**Diagnostician.** The run diagnostics, the probes (can a fresh critic predict the outcome from a position; how close is a copy to its teacher), and the patterns of [Reading a league](diagnostics.md), "From readings to levers", as rules that name the hypothesis families they point to.

**Hypothesis crew.** After each evaluation and diagnosis: carry on unchanged (most turns), change something (with the readings that would confirm it and a give-up rule), measure first (a probe instead of days of training), branch (with spare capacity), stop a line, or ask the human while carrying on with a safe default. One LLM, a crew or a human: an implementation detail.

| Family | Levers | Readings that point to it | Cheap test first |
|---|---|---|---|
| **Network shapes** | the kind, layers, width, heads; the critic apart from the actor | exploiters gain but mains don't; a bigger fresh critic explains more | network selection on equal experience; the critic probe |
| **Training settings** | learning rate, decisions per update, passes, clip, entropy, γ and λ, budgets; the warm-up's teacher and rounds; the league's roles, pools and evaluation games | runs move the policy a lot and win no more; runs barely move; entropy collapses; the critic explains nothing | population-based training in the league |
| **Reward shapes** | the weights of the game's shapers and event rewards; new ones at the game's extension point | shaping large against the outcome, or varying with play | the critic probe; the game validator |

What makes an experiment efficient, in order: a probe before a run; one change at a time unless two attack the same cause; ranked by expected gain against hours; resume from checkpoints; stop by the give-up rule written before it started.

**Applying.** Options go through the option applier, at a generation's boundary, then checked in the next run's log. Reward changes go through the reward shaper and the shaper verifier. Other code at an extension point the human defined (a network in the network registry) passes the same kind of gate: lint, the tests, and the game validator. Everything else goes to the human: the method, the rules, a new league from scratch, a larger budget.

**The orchestrator and the semi-fixed flow (agreed).** The order of a turn's steps is fixed; what a decision asks for is not.
- **The skeleton, every generation:** generation done → evaluate and diagnose, side by side → decide → prepare the decision's tasks → start the next generation → the note.
- **The orchestrator** is fixed code, a state machine: it posts the request for each step and moves on when its answer arrives on the channel. It decides nothing itself. Its state is in the study store, so after a crash it resumes where it was.
- **Every step has a time limit and a safe default** (the crew silent past its limit: "carry on unchanged"), so the league is never left idle.
- **The decision is a list of typed tasks.** The orchestrator routes each by its kind to the **builder and verifier pair** registered for it:

  | Task kind | Builder | Verifier |
  |---|---|---|
  | change options | option applier | the next run's recorded settings |
  | reward change | reward shaper | shaper verifier |
  | new network family | network builder | network verifier: fits the game's observations and actions, its checkpoints save and load, tests exist and pass, a short training on the toy game learns |
  | anything with no registered pair | none: the human's queue (later, the tool maker) | |

- **The pairs are a registry,** like the framework's others: teaching the system a new kind of change is registering one pair, and the orchestrator doesn't change.
- **The league stays stopped until every task is done or has failed.** A failure goes back to the crew, which decides again; no answer in time, "carry on unchanged".
- **For example, a new network family:** the crew's tasks are "new network family" and "use it for side A"; the builder writes it, the verifier accepts it, network selection compares it with the current shape on equal experience, and if it holds, the option applier sets side A's network to it, which runs a warm-up before the generation.

**The study store (agreed).** A **study** is the whole research effort on one game, across every league it starts or branches. It has a store of its own, a database through the ORM, holding what the components share:
- **the channel:** an append-only log of typed messages, every component's posts;
- **the ledger:** one record per decision: hypothesis, change, commit, readings expected and obtained, verdict, compute spent, whether provisional. Read before every decision, it stops the system repeating itself and lets a new session take over.

Each component keeps its own working state. The league's database stays as it is, read only through the consultant: a study outlives any one league, and the league knows nothing about the research around it.

**The happy path of one generation (agreed):**

```mermaid
sequenceDiagram
    participant L as League
    participant C as Channel (study store)
    participant T as Orchestrator
    participant E as Evaluator
    participant D as Diagnostician
    participant Q as Consultant
    participant H as Hypothesis crew
    participant B as Builder (by task kind)
    participant V as Verifier (by task kind)
    participant O as Option applier
    participant R as Reporter
    L->>C: generation n done (stopped, waiting)
    C->>T: generation n done
    par
        T->>E: evaluate generation n
        E->>Q: candidates, incumbents, each side's fixed opponents
        E->>C: verdict per side
    and
        T->>D: diagnose generation n
        D->>Q: the runs' records
        D->>C: readings and patterns
    end
    T->>H: decide generation n's next step
    H->>Q: questions about the league
    H->>C: decision (ledger entry): its tasks, questions with defaults
    loop each task that needs building
        T->>B: the task
        B->>V: the code change with its tests
        V->>C: accepted (commit), or rejected (back to the crew)
    end
    T->>O: the options, and the accepted commits
    O->>L: apply them, start generation n+1
    L->>O: the first run's recorded settings
    O->>C: applied and confirmed
    T->>R: write generation n's note
    R->>C: the note (the human reads it when they like)
```

**The human.** An intake at the start (the game, the budget, the fixed opponents, what the agents may decide alone), then an async queue of questions with defaults, and the note after each generation.

### The contracts (agreed)

Kept to what a working system needs. Messages point to the framework's reports rather than copying them.

**A message:** `{id, at, kind, from, generation, payload}`
- `id`: increasing, so the order of messages is their order in time.
- `at`: when it was posted (UTC).
- `kind`: one of the kinds below.
- `from`: the component that posted it (`league`, `evaluator`, `diagnostician`, `crew`, `rewardShaper`, `shaperVerifier`, `optionApplier`, `orchestrator`, `human`).
- `generation`: the generation it is about.
- `payload`: by kind:

| Kind | From | Payload | Meaning |
|---|---|---|---|
| `generationDone` | league | `{}` | the generation finished; the league is stopped |
| `verdict` | evaluator | per side: `{side, result, score, bestSoFar, noise}` | `score`: the generation's best candidate's worst-case win rate against the side's fixed opponents; `bestSoFar`: the incumbent's; `result` is `better` when `score − bestSoFar > noise`, `worse` when `bestSoFar − score > noise`, else `level` |
| `diagnosis` | diagnostician | `{findings, pointsTo, report}` | `findings`: plain lines; `pointsTo`: the hypothesis families they point to (`networkShape`, `trainingSettings`, `rewardShape`); `report`: the path of the runs' diagnoses |
| `decision` | crew, or the orchestrator's default | `{choice, hypothesis, tasks, questions}` | `choice`: `carryOn`, `change` or `stopLine`; `tasks`: `[{kind, spec, status}]`, `kind` one of `options`, `reward`, `networkFamily`, `status` `open` until done; `questions`: `[{text, default}]` |
| `taskDone` | a verifier, or the option applier | `{task, accepted, reason, commit}` | `task`: its index in the decision's `tasks`; `reason` when not accepted; `commit` when code changed |
| `applied` | option applier | `{options, commits}` | posted only once the next run's recorded settings match |
| `answer` | human | `{question, text}` | `question`: the `Question`'s id |

**The study store:**

| Table | Columns | Meaning |
|---|---|---|
| `Message` | the message's fields | the channel; rows are only added |
| `LedgerEntry` | `generation, hypothesis, change, expected, giveUp, result, provisional` | one per decision that changes something; `result`: `open`, `confirmed`, `refuted` or `abandoned`; `provisional`: it rests on a question's default |
| `Question` | `text, default, deadline, answer` | `answer` empty until the human answers |

**Where the orchestrator is,** read from the generation's last message:

| Last message | Next step |
|---|---|
| `generationDone` | evaluate and diagnose |
| `verdict` and `diagnosis` both in | decide |
| `decision` with open tasks | build the next open task, or apply when only `options` remain |
| `decision` with `carryOn` | apply (no change) |
| `taskDone` not accepted | decide again, with the reason |
| `applied` | write the note; wait for the next `generationDone` |

### Examples, for whoever implements it

A two-sided game, its sides `A` and `B`. Each example is one generation's messages, in order (`id`, `at` left out).

**1. Still improving: carry on.**
```json
{"kind": "generationDone", "from": "league", "generation": 3, "payload": {}}
{"kind": "verdict", "from": "evaluator", "generation": 3, "payload": [
  {"side": "A", "result": "better", "score": 0.58, "bestSoFar": 0.49, "noise": 0.07},
  {"side": "B", "result": "level",  "score": 0.52, "bestSoFar": 0.50, "noise": 0.07}]}
{"kind": "diagnosis", "from": "diagnostician", "generation": 3, "payload": {
  "findings": ["A's runs end above their start", "B's runs move little and hold"],
  "pointsTo": [], "report": "training/leagues/l1/report/runs.txt"}}
{"kind": "decision", "from": "crew", "generation": 3, "payload": {
  "choice": "carryOn", "hypothesis": "", "tasks": [], "questions": []}}
{"kind": "applied", "from": "optionApplier", "generation": 3, "payload": {"options": {}, "commits": []}}
```
No ledger entry: nothing changed. The note says A got better, and the next generation started as it was.

**2. Stalled: change a training setting.**
```json
{"kind": "verdict", "from": "evaluator", "generation": 5, "payload": [
  {"side": "A", "result": "level", "score": 0.47, "bestSoFar": 0.45, "noise": 0.07},
  {"side": "B", "result": "level", "score": 0.49, "bestSoFar": 0.50, "noise": 0.07}]}
{"kind": "diagnosis", "from": "diagnostician", "generation": 5, "payload": {
  "findings": ["B's runs change their likeliest move on 45% of positions and win no more"],
  "pointsTo": ["trainingSettings"], "report": "training/leagues/l1/report/runs.txt"}}
{"kind": "decision", "from": "crew", "generation": 5, "payload": {
  "choice": "change", "hypothesis": "B's updates follow noise",
  "tasks": [{"kind": "options", "spec": {"B.ppo.learning-rate": 1e-4, "B.ppo.collect-steps": 32768}, "status": "open"}],
  "questions": []}}
{"kind": "applied", "from": "optionApplier", "generation": 5, "payload": {
  "options": {"B.ppo.learning-rate": 1e-4, "B.ppo.collect-steps": 32768}, "commits": []}}
```
`LedgerEntry`: `{generation: 5, hypothesis: "B's updates follow noise", change: "B: learning rate 1e-4, 32,768 decisions an update", expected: "B's runs end 7+ points above their start", giveUp: "2 generations with no gain", result: "open", provisional: false}`. Two generations later the crew sets `result` to `confirmed` or `refuted`.

**3. A reward change, rejected once.**
```json
{"kind": "decision", "from": "crew", "generation": 7, "payload": {
  "choice": "change", "hypothesis": "B doesn't learn to block A's goal",
  "tasks": [{"kind": "reward", "spec": "B: a shaper for the distance between B's nearest piece and A's shortest way to its goal, weight 0.25", "status": "open"}],
  "questions": []}}
{"kind": "taskDone", "from": "shaperVerifier", "generation": 7, "payload": {
  "task": 0, "accepted": false, "reason": "the potential isn't 0 at the end of the game", "commit": null}}
{"kind": "decision", "from": "crew", "generation": 7, "payload": {
  "choice": "change", "hypothesis": "B doesn't learn to block A's goal",
  "tasks": [{"kind": "reward", "spec": "the same shaper, its potential 0 wherever play ends", "status": "open"}],
  "questions": []}}
{"kind": "taskDone", "from": "shaperVerifier", "generation": 7, "payload": {
  "task": 0, "accepted": true, "reason": "", "commit": "4f2a9c1"}}
{"kind": "applied", "from": "optionApplier", "generation": 7, "payload": {"options": {}, "commits": ["4f2a9c1"]}}
```

**4. A change nobody can build yet: a question with a default.**
```json
{"kind": "decision", "from": "crew", "generation": 9, "payload": {
  "choice": "carryOn", "hypothesis": "a transformer network may suit B better",
  "tasks": [],
  "questions": [{"text": "Build a transformer network family for B? About a day of work and a warm-up.",
                 "default": "carry on with the current network; ask again at generation 11"}]}}
```
No pair is registered for a transformer family that doesn't exist yet, so the crew asks instead of tasking. `Question`: `{text: ..., default: ..., deadline: <generation 11's end>, answer: null}`. The ledger entry is `provisional: true`, since it rests on the default. When an `answer` arrives, the crew reads it at its next decision.

**5. The crew is silent past its time limit.**
```json
{"kind": "decision", "from": "orchestrator", "generation": 12, "payload": {
  "choice": "carryOn", "hypothesis": "", "tasks": [], "questions": []}}
```
The orchestrator posts the safe default as the decision, so the league never waits, and the note says the decision was the default.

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
