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
- **About 30 minutes a week of a person's time,** reading the notes and answering the questions waiting.
- **Never idle, never on a setup known to be stuck:** each generation's next step is decided within an hour of its end.
- **It doesn't fool itself:** no decision rests on a difference within the noise, and no idea already shown not to work is tried again.

**How the training runs.** The trainer judges nothing: it runs one unit of training it is told (a warm-up round or a generation), reports, and stops. Everything else is decided after each unit: whether the warm-up is good enough or needs another round (up to its maximum), whether the players still get better from one generation to the next (often the answer is "carry on unchanged") or have stalled, and what to do then: change the training settings, the budgets or a network's shape (a new shape first relearns the basics in a warm-up), or start a new league, warmed up from an earlier checkpoint or a teacher.

**What a person sees.** The framework's reports stay as they are (the summary, the standings, the runs' diagnoses, the plots). On top of them, after each unit of training, one note:

```
<league> · <warm-up round | generation> <n> done · stopped, waiting for its next step

Did either side get better? (each against its own fixed opponents)
  <side A>:  <rate> [<low>, <high>]; best so far: <rate>    → better / level / worse
  <side B>:  <rate> [<low>, <high>]; best so far: <rate>    → better / level / worse

What it found                                                (the runs' diagnoses)
  <what the readings say, in a line each, and what they point to>

Decision
  judged:   still learning / stalled                       (over the last generations)
  next:     <another warm-up round | the next generation | a new league | stop>
  change:   <what changes, or "carry on unchanged">
  expects:  <the readings that would show it worked, and by when>
  gives up: <when it stops trying this, and what comes next in line>
  applied:  <confirmed in the next run's settings>; <the next unit> started

Waiting for you (<k>)
  <a question, its evidence, and what happens if it gets no answer>

Ideas tried: <count> · worked · didn't help · being tested · waiting for you
```

So three things are new for a person: **the decision** (what was seen, what changed, what's expected, when it gives up), **the questions waiting**, each with what happens without an answer, and **the ideas tried**.

**Each side has its own yardstick.** In an asymmetric game a side is measured against fixed players of the other side, so each side's number is compared with itself over time, never with the other side's. In a symmetric game one pool of fixed players serves both, played from both seats.

## 2. Architecture (approved)

### Principles

- **Human plus agent.** LLMs can write code, but they can't yet decide well what should be built. So the human decides what *can* be built and tried (the hypothesis families, the extension points of the code, the tools), and the agents decide what to try within them.
- **Components are roles, not implementations.** Each has a job and a contract (what it reads, what it posts). Whether fixed code, one LLM, a group of LLMs or a human fills a role is a detail that can change over time.
- **Never wait for a human.** The human may answer and steer, but the system can't count on them being there.
- **Every decision rests on an evaluation,** judged by the trainer's noise rule (two standard errors), never on training rewards or a single run.
- **Everything is recorded:** what was tried, why, what it cost, and what came of it.

### Scope, for now

- **Turn-based games of two sides, where one side's win is the other's loss** (two-player zero-sum), symmetric or asymmetric.
  - **Asymmetric:** each side has its own population and networks, as the league does today.
  - **Symmetric:** one population whose players play either seat. To build first (below, "Symmetric games").
- **The givens:** a game registered under the `Game` protocol: its environment (observations, the legal-action mask, the rules, the outcome), and optionally scripted bots, shapers and action kinds. The rules are fixed: nothing in the system changes them.
- **Not yet:** more than two players, or games that aren't zero-sum: they need other equilibria than the league's Nash mixes.

### The workflow

One turn of the loop is one unit of training: a warm-up round or a generation. The orchestrator calls each component in turn and records what it returns on the channel; components never call each other or watch the channel (the consultant aside, which the LLM components ask while they work).

```
 ┌──────────────────────────────────── the channel ────────────────────────────────────┐
 │ lifecycle events · verdicts · diagnoses · decisions and tasks · applied changes ·   │
 │ questions and answers                                                               │
 └─────────────────────────────────────────────────────────────────────────────────────┘
     ▲ the orchestrator writes each component's result to it; it is the record and the resume point

 Trainer ──► Evaluator ──► Diagnostician ──► Hypothesis crew ──┬─► Option applier ───────────────┐
   ▲  │                        │                 │            └─► Reward shaper ─► Shaper verifier ┤
   │  └──► Reporter            └──► Consultant ◄─┘                                               │
   └─────────────────────────────────────────────────────────────────────────────────────────┘
                                                       Human: reads the note, answers questions
```

**The components (agreed).** Each is separate from the start, with a contract (what it reads, what it posts). What fills it can be switched later, one agent for a crew or one machine for a cluster, without the others noticing. For now each is filled with what the framework already has.

| Component | Its job | Reads | Posts | For now |
|---|---|---|---|---|
| **Orchestrator** | moves each turn through its fixed steps, routes the decision's tasks, never decides anything itself | the channel | requests for each step | fixed code: a state machine |
| **Trainer** | runs the unit of training it is told (a warm-up round or a generation of a league) with the options it is given, then stops; judges nothing | the unit, its options | lifecycle events | the framework's warm-up and league, on one machine |
| **Reporter** | the trainer's lifecycle as events, and the note after each unit | the trainer's progress, the decision | events, the note | fixed code over the league's log and reports |
| **Consultant** | answers questions about the league, so no other component reads its storage | questions | answers | fixed queries over the registry and reports, an LLM composing them |
| **Evaluator** | did a player get better? | candidates, incumbents | a verdict per side | fixed code over the framework's measures (rates against each side's fixed opponents, worst cases, a copy against its teacher), judged by its own rule |
| **Diagnostician** | why a side is or isn't improving | the consultant, the run diagnostics | readings, the patterns they match | the run diagnostics, read against [Reading a league](diagnostics.md) by an LLM |
| **Hypothesis crew** | what to try next, as tasks for the appliers | verdicts, diagnoses, the ledger | a decision, its tasks | one LLM |
| **Option applier** | applies the options and commits, starts the next unit, and checks the settings took | the decision's options and commits | the change, confirmed | the league config and the existing commands |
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

**Trainer.** A glorified trainer: it runs a warm-up round or a generation of a league, as told, and stops. It judges nothing: not whether a warm-up is good enough, not whether a side has stalled. Where and how it runs (one CPU, one machine, a cluster of GPUs) is hidden behind one interface: run this unit with these options, its status, stop.

**Evaluator: the core of the feedback loop.** Every decision rests on whether a player got better.
- **Better than whom:** after a generation, each side's incumbent (its current best, the deployment pick) against each candidate the generation made; after a warm-up round, the round's copy against the previous round's, and against its teacher.
- **On what:** each side's fixed opponents, which never change, so strength sits on one scale across generations; then the incumbent and the league's current Nash mix.
- **The score and the rule:** the worst case over those opponents; a candidate replaces the incumbent when its score is higher by more than two standard errors, on the same opponents and seeds.
- **Efficiently:** games are played until the answer is clear, by a sequential test (SPRT), so a clear answer costs few games.
- **Its output:** a verdict per side (better, level or worse, with its margin), and strength gained per hour of compute.

**Reporter.** The trainer's lifecycle as events: league started, warm-up round done, run started (with its settings), run evaluated, run done, matches done, generation done, crashed, stopped, budget spent. Facts only; the judgements are the evaluator's and the crew's.

**Consultant.** Answers questions such as "a side's main's win rate against the other side's mix, by generation", "who is in each mix now", "which runs ended above their start beyond noise". First as fixed queries over the league's stores; an LLM in front composes them for free questions.

**Diagnostician.** The run diagnostics, the probes (can a fresh critic predict the outcome from a position; how close is a copy to its teacher), and the patterns of [Reading a league](diagnostics.md), "From readings to levers", as rules that name the hypothesis families they point to.

**Hypothesis crew.** After each evaluation and diagnosis it judges the trend (still learning, or stalled) and decides the next unit: another warm-up round (up to the maximum) or the first generation; the next generation unchanged (most turns); change something (with the readings that would confirm it and a give-up rule), measure first (a probe instead of days of training), branch (with spare capacity), a new league warmed up from an earlier checkpoint or a teacher, stop a line, or ask the human while carrying on with a safe default. One LLM, a crew or a human: an implementation detail.

| Family | Levers | Readings that point to it | Cheap test first |
|---|---|---|---|
| **Network shapes** | the kind, layers, width, heads; the critic apart from the actor | exploiters gain but mains don't; a bigger fresh critic explains more | network selection on equal experience; the critic probe |
| **Training settings** | learning rate, decisions per update, passes, clip, entropy, γ and λ, budgets; the warm-up's teacher and rounds; the league's roles, pools and evaluation games | runs move the policy a lot and win no more; runs barely move; entropy collapses; the critic explains nothing | population-based training in the league |
| **Reward shapes** | the weights of the game's shapers and event rewards; new ones at the game's extension point | shaping large against the outcome, or varying with play | the critic probe; the game validator |

What makes an experiment efficient, in order: a probe before a run; one change at a time unless two attack the same cause; ranked by expected gain against hours; resume from checkpoints; stop by the give-up rule written before it started.

**Applying.** Options go through the option applier, between units, then checked in the next run's log. Reward changes go through the reward shaper and the shaper verifier. Other code at an extension point the human defined (a network in the network registry) passes the same kind of gate: lint, the tests, and the game validator. Everything else goes to the human: the method, the rules, a new league from scratch, a larger budget.

**The orchestrator and the semi-fixed flow (agreed).** The order of a turn's steps is fixed; what a decision asks for is not.
- **The skeleton, every unit of training:** unit done → evaluate and diagnose, side by side → decide → prepare the decision's tasks → run the next unit → the note.
- **The orchestrator** is fixed code, a state machine: it calls each step's component, records its result on the channel, and moves on. It decides nothing itself. Its state is in the study store, so after a crash it resumes where it was.
- **Every step has a time limit and a safe default** (the crew silent past its limit: the next generation unchanged, or during a warm-up the next round up to its maximum), so the trainer is never left idle.
- **The decision names the next unit and lists its typed tasks.** Options always go to the option applier, which also runs the next unit; the orchestrator routes every other task by its kind to the **builder and verifier pair** registered for it:

  | Task kind | Builder | Verifier |
  |---|---|---|
  | reward change | reward shaper | shaper verifier |
  | new league | option applier: its config (its base: an earlier checkpoint or a teacher) | the league's first recorded settings |
  | new network family | network builder | network verifier: fits the game's observations and actions, its checkpoints save and load, tests exist and pass, a short training on the toy game learns |
  | anything with no registered pair | none: the human's queue (later, the tool maker) | |

- **The pairs are a registry,** like the framework's others: teaching the system a new kind of change is registering one pair, and the orchestrator doesn't change.
- **The trainer stays stopped until every task is done or has failed.** A failure goes back to the crew, which decides again; no answer in time, the safe default.
- **For example, a new network family:** the crew's tasks are "new network family" and "use it for side A"; the builder writes it, the verifier accepts it, network selection compares it with the current shape on equal experience, and if it holds, the crew sets side A's network to it and runs warm-up rounds for side A before the next generation.

**The study store (agreed).** A **study** is the whole research effort on one game, across every league it starts or branches. It has a store of its own, a database through the ORM, holding what the components share:
- **the channel:** an append-only log of typed messages, each component's results as the orchestrator recorded them;
- **the ledger:** one record per decision: hypothesis, change, commit, readings expected and obtained, verdict, compute spent, whether provisional. Read before every decision, it stops the system repeating itself and lets a new session take over.

Each component keeps its own working state. The league's database stays as it is, read only through the consultant: a study outlives any one league, and the league knows nothing about the research around it.

**The happy path of one unit of training (agreed):**

```mermaid
sequenceDiagram
    participant TR as Trainer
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
    TR->>C: unit done (a warm-up round or a generation; stopped)
    C->>T: unit done
    par
        T->>E: evaluate the unit
        E->>Q: candidates, incumbents, each side's fixed opponents
        E->>C: verdict per side
    and
        T->>D: diagnose the unit
        D->>Q: the runs' records
        D->>C: readings and patterns
    end
    T->>H: decide the next unit
    H->>Q: questions about the league
    H->>C: decision (ledger entry): the next unit, its tasks, questions with defaults
    loop each task that needs building
        T->>B: the task
        B->>V: the code change with its tests
        V->>C: accepted (commit), or rejected (back to the crew)
    end
    T->>O: the next unit, its options, the accepted commits
    O->>TR: apply them, run the next unit
    TR->>O: the first run's recorded settings
    O->>C: applied and confirmed
    T->>R: write the unit's note
    R->>C: the note (the human reads it when they like)
```

**The human.** An intake at the start (the game, the budget, the fixed opponents, what the agents may decide alone), then an async queue of questions with defaults, and the note after each generation.

### The contracts (agreed)

Kept to what a working system needs. Messages point to the framework's reports rather than copying them.

**A message:** `{id, at, kind, from, league, unit, number, payload}`
- `id`: increasing, so the order of messages is their order in time.
- `at`: when it was posted (UTC).
- `kind`: one of the kinds below.
- `from`: the component that posted it (`trainer`, `evaluator`, `diagnostician`, `crew`, `rewardShaper`, `shaperVerifier`, `optionApplier`, `orchestrator`, `human`).
- `league`, `unit`, `number`: the unit of training it is about: `unit` is `warmupRound` or `generation`, `number` its number in that league.
- `payload`: by kind:

| Kind | From | Payload | Meaning |
|---|---|---|---|
| `trainingDone` | trainer | `{}` | the unit finished; the trainer is stopped |
| `verdict` | evaluator | per population: `{population, result, score, bestSoFar, noise}` | after a generation: `score` is its best candidate's worst-case win rate against the population's fixed opponents, `bestSoFar` the incumbent's; after a warm-up round: the round's copy against the previous round's. `result` is `better` when `score − bestSoFar > noise`, `worse` when `bestSoFar − score > noise`, else `level` |
| `diagnosis` | diagnostician | `{findings, pointsTo, report}` | `findings`: plain lines; `pointsTo`: the hypothesis families they point to (`networkShape`, `trainingSettings`, `rewardShape`); `report`: the path of the runs' diagnoses |
| `decision` | crew, or the orchestrator's default | `{judged, next, hypothesis, tasks, questions}` | `judged`: `learning` or `stalled`; `next`: `{league, unit}`, the unit to run (`warmupRound` or `generation`), or `null` to stop; `tasks`: `[{kind, spec, status}]`, `kind` one of `options`, `newLeague`, `reward`, `networkFamily`, `status` `open` until done; `questions`: `[{text, default}]` |
| `taskDone` | a verifier, or the option applier | `{task, accepted, reason, commit}` | `task`: its index in the decision's `tasks`; `reason` when not accepted; `commit` when code changed |
| `applied` | option applier | `{options, commits}` | posted once the next unit's recorded settings match; the next unit has started |
| `answer` | human | `{question, text}` | `question`: the `Question`'s id |

**The study store:**

| Table | Columns | Meaning |
|---|---|---|
| `Message` | the message's fields | the channel; rows are only added |
| `LedgerEntry` | `league, unit, number, hypothesis, change, expected, giveUp, result, provisional` | one per decision that changes something, after the unit it names; `result`: `open`, `confirmed`, `refuted` or `abandoned`; `provisional`: it rests on a question's default |
| `Question` | `text, default, deadline, answer` | `answer` empty until the human answers |

**Where the orchestrator is,** read from the last messages of the latest unit:

| Last message | Next step |
|---|---|
| `trainingDone` | evaluate and diagnose |
| `verdict` and `diagnosis` both in | decide |
| `decision` with open tasks other than `options` | build the next one |
| `decision` with only `options` open, or none | apply, and run `next` |
| `decision` with `next` null | stop; wait for an answer or a new decision |
| `taskDone` not accepted | decide again, with the reason |
| `applied` | write the note; wait for the next `trainingDone` |

### Examples, for whoever implements it

A two-sided game, its sides `A` and `B`. Each example is one unit's messages, in order (`id`, `at` and `league` left out where they don't matter).

**1. A warm-up round: another round, then the first generation.**
```json
{"kind": "trainingDone", "from": "trainer", "unit": "warmupRound", "number": 2, "payload": {}}
{"kind": "verdict", "from": "evaluator", "unit": "warmupRound", "number": 2, "payload": [
  {"population": "B", "result": "better", "score": 0.61, "bestSoFar": 0.55, "noise": 0.05}]}
{"kind": "decision", "from": "crew", "unit": "warmupRound", "number": 2, "payload": {
  "judged": "learning", "next": {"league": "l1", "unit": "warmupRound"},
  "hypothesis": "", "tasks": [], "questions": []}}
```
Round 2's copy beat round 1's beyond noise, so the crew runs round 3. Had it been `level`, or round 3 the maximum, `next` would be `{"league": "l1", "unit": "generation"}`.

**2. Still improving: the next generation, unchanged.**
```json
{"kind": "trainingDone", "from": "trainer", "unit": "generation", "number": 3, "payload": {}}
{"kind": "verdict", "from": "evaluator", "unit": "generation", "number": 3, "payload": [
  {"population": "A", "result": "better", "score": 0.58, "bestSoFar": 0.49, "noise": 0.07},
  {"population": "B", "result": "level",  "score": 0.52, "bestSoFar": 0.50, "noise": 0.07}]}
{"kind": "diagnosis", "from": "diagnostician", "unit": "generation", "number": 3, "payload": {
  "findings": ["A's runs end above their start", "B's runs move little and hold"],
  "pointsTo": [], "report": "training/leagues/l1/report/runs.txt"}}
{"kind": "decision", "from": "crew", "unit": "generation", "number": 3, "payload": {
  "judged": "learning", "next": {"league": "l1", "unit": "generation"},
  "hypothesis": "", "tasks": [], "questions": []}}
{"kind": "applied", "from": "optionApplier", "unit": "generation", "number": 3, "payload": {"options": {}, "commits": []}}
```
No ledger entry: nothing changed.

**3. Stalled: change a training setting.**
```json
{"kind": "diagnosis", "from": "diagnostician", "unit": "generation", "number": 5, "payload": {
  "findings": ["B's runs change their likeliest move on 45% of positions and win no more"],
  "pointsTo": ["trainingSettings"], "report": "training/leagues/l1/report/runs.txt"}}
{"kind": "decision", "from": "crew", "unit": "generation", "number": 5, "payload": {
  "judged": "stalled", "next": {"league": "l1", "unit": "generation"},
  "hypothesis": "B's updates follow noise",
  "tasks": [{"kind": "options", "spec": {"B.ppo.learning-rate": 1e-4, "B.ppo.collect-steps": 32768}, "status": "open"}],
  "questions": []}}
{"kind": "applied", "from": "optionApplier", "unit": "generation", "number": 5, "payload": {
  "options": {"B.ppo.learning-rate": 1e-4, "B.ppo.collect-steps": 32768}, "commits": []}}
```
`LedgerEntry`: `{league: "l1", unit: "generation", number: 5, hypothesis: "B's updates follow noise", change: "B: learning rate 1e-4, 32,768 decisions an update", expected: "B's runs end 7+ points above their start", giveUp: "2 generations with no gain", result: "open", provisional: false}`. Two generations later the crew sets `result` to `confirmed` or `refuted`.

**4. A reward change, rejected once.**
```json
{"kind": "decision", "from": "crew", "unit": "generation", "number": 7, "payload": {
  "judged": "stalled", "next": {"league": "l1", "unit": "generation"},
  "hypothesis": "B doesn't learn to block A's goal",
  "tasks": [{"kind": "reward", "spec": "B: a shaper for the distance between B's nearest piece and A's shortest way to its goal, weight 0.25", "status": "open"}],
  "questions": []}}
{"kind": "taskDone", "from": "shaperVerifier", "unit": "generation", "number": 7, "payload": {
  "task": 0, "accepted": false, "reason": "the potential isn't 0 at the end of the game", "commit": null}}
{"kind": "decision", "from": "crew", "unit": "generation", "number": 7, "payload": {
  "judged": "stalled", "next": {"league": "l1", "unit": "generation"},
  "hypothesis": "B doesn't learn to block A's goal",
  "tasks": [{"kind": "reward", "spec": "the same shaper, its potential 0 wherever play ends", "status": "open"}],
  "questions": []}}
{"kind": "taskDone", "from": "shaperVerifier", "unit": "generation", "number": 7, "payload": {
  "task": 0, "accepted": true, "reason": "", "commit": "4f2a9c1"}}
{"kind": "applied", "from": "optionApplier", "unit": "generation", "number": 7, "payload": {"options": {}, "commits": ["4f2a9c1"]}}
```

**5. A new league, warmed up from an earlier checkpoint.**
```json
{"kind": "decision", "from": "crew", "unit": "generation", "number": 9, "payload": {
  "judged": "stalled", "next": {"league": "l2", "unit": "warmupRound"},
  "hypothesis": "l1's B population has narrowed; a fresh league from its best player escapes it",
  "tasks": [{"kind": "newLeague", "spec": {"name": "l2", "A": {"base": "training/leagues/l1/deploy/A.pt"},
             "B": {"teacher": "training/leagues/l1/deploy/B.pt", "maxRounds": 4}}, "status": "open"}],
  "questions": []}}
```
The option applier writes `l2`'s config and starts its first warm-up round; from then on the messages carry `"league": "l2"`.

**6. A change nobody can build yet: a question with a default.**
```json
{"kind": "decision", "from": "crew", "unit": "generation", "number": 11, "payload": {
  "judged": "stalled", "next": {"league": "l2", "unit": "generation"},
  "hypothesis": "a transformer network may suit B better", "tasks": [],
  "questions": [{"text": "Build a transformer network family for B? About a day of work and a warm-up.",
                 "default": "carry on with the current network; ask again after generation 13"}]}}
```
No pair is registered for a family that doesn't exist yet, so the crew asks instead of tasking. `Question`: `{text, default, deadline: <after generation 13>, answer: null}`; the ledger entry is `provisional: true`. When an `answer` arrives, the crew reads it at its next decision.

**7. The crew is silent past its time limit.**
```json
{"kind": "decision", "from": "orchestrator", "unit": "generation", "number": 12, "payload": {
  "judged": "learning", "next": {"league": "l2", "unit": "generation"},
  "hypothesis": "", "tasks": [], "questions": []}}
```
The orchestrator posts the safe default, so the trainer never waits, and the note says the decision was the default.

## 3. Program design (being agreed)

### Pull, with one caller (agreed)

- **The orchestrator is the only caller and the only writer.** It calls each component through its interface; the component returns a typed result; the orchestrator writes it to the channel as a message `from` that component. Nothing subscribes to the channel: the orchestrator's loop is the only thing that moves.
- **Every call has a deadline:** the orchestrator runs it with the step's time limit (an LLM component is a subprocess with a timeout); past it, the safe default.
- **The trainer is polled:** `start()` returns once the unit runs; the orchestrator calls `status()` every few minutes (a config key) until it is done or failed. A remote trainer or a cluster needs no way to call back.
- **The human is polled too:** answers go into the store by a command (`make research-answer`); the crew finds them in its briefing at its next decision; a stopped line polls the store for them.
- **The consultant is the exception:** the LLM components ask it while they work, as a command they may run; it only reads.

### The control flow (agreed)

`+` new code, `~` a change to existing code:

```
+ python -m whitechapel.research --study <name>
+ Orchestrator.run()
+   loop:
+     turn = Turn.of(store.latestUnit())                    # where we are, from the last messages
+     turn.next:
+       "await"  → trainer.status(unit) every few minutes until done or failed
+                   → store.post(trainingDone)
+       "assess" → in parallel:
+                   evaluator.evaluate(unit)      → store.post(verdict)
+                   diagnostician.diagnose(unit)  → store.post(diagnosis)
+       "decide" → crew.decide(briefing)                    # JSON checked against the contract
+                   → store.post(decision), store.addLedgerEntry(), store.addQuestions()
+       "build"  → PAIRS[task.kind]:
+                   builder.build(task)     → change (a commit on a branch)
+                   verifier.verify(change) → store.post(taskDone)
+       "apply"  → optionApplier.apply(decision, commits)
+                   → trainer.start(next unit, options, commits)
+                   → trainer.recordedSettings(next unit) == options → store.post(applied)
+       "report" → reporter.note(unit)                       # the note, beside the framework's reports
+       "stopped"→ poll the store for an answer or a new decision

+ RemoteTrainer (for now): make remote-push, remote-setup, remote-league
~   league: --generations already stops after N; the applier passes done + 1
~   warm-up: + run up to round k, then stop
```

**Failures (agreed):**

| Failure | Handling |
|---|---|
| a component's answer breaks the contract (an LLM's JSON doesn't parse, a field is missing) | asked once more, with the error; then the safe default, and the note says so |
| a step runs past its time limit | the safe default |
| a verifier rejects | back to the crew with the reason |
| the trainer or its machine fails (a crash, ssh down) | stop: a question to the human with the error, and wait; training can't go on |
| a bug in the orchestrator | fail fast: it crashes, and resumes from the store when restarted |

### The interfaces (agreed)

All results are frozen dataclasses.

```python
class Trainer(Protocol):
    def start(self, unit: Unit, options: Options, commits: list[str]) -> None   # returns once running
    def status(self, unit: Unit) -> TrainerStatus                               # running | done | failed(reason)
    def recordedSettings(self, unit: Unit) -> Options | None                    # None until its first run logs them

class Evaluator(Protocol):
    def evaluate(self, unit: Unit) -> list[Verdict]                              # one per side

class Diagnostician(Protocol):
    def diagnose(self, unit: Unit) -> Diagnosis

class Crew(Protocol):
    def decide(self, briefing: Briefing) -> Decision
    # Briefing: the unit, its verdicts and diagnosis, the ledger, the answers, the failure to redo (or None)

class Builder(Protocol):
    def build(self, task: Task) -> Change                                        # a commit on a branch, with its tests

class Verifier(Protocol):
    def verify(self, change: Change) -> TaskResult                               # accepted, or the rule broken

class OptionApplier(Protocol):
    def apply(self, decision: Decision, commits: list[str]) -> Applied           # starts the next unit, confirms its settings

class Reporter(Protocol):
    def note(self, unit: Unit) -> Path

class Consultant(Protocol):                                                      # asked by the LLM components while they work
    def ask(self, question: str) -> str
```

### The file layout (agreed)

It follows the repository's conventions (`doc/guidelines.md`): one job per package, one class per file, a command's settings in its package's `config/`, tests mirroring the source. `+` new, `~` changed:

```
+ packages/research/                              # the research loop: one job, a new package
+   pyproject.toml                                # depends on core, train (the league's registry), sqlalchemy
+   config/research.toml                          # the study, the league config, poll interval, time limits, budget
+   src/whitechapel/research/
+     __main__.py                                 # python -m whitechapel.research: run, --answer, --status
+     orchestrator.py                             # Orchestrator: the loop
+     turn.py                                     # Turn: the next step, read from the last messages
+     research_config.py                          # ResearchConfig: settings, each with option()
+     contracts/                                  # one frozen dataclass or enum per file
+       unit.py  unit_kind.py  options.py  verdict.py  diagnosis.py  decision.py  task.py  task_kind.py
+       change.py  task_result.py  applied.py  briefing.py  trainer_status.py
+     store/                                      # the study store: one ORM model per file
+       message.py  ledger_entry.py  question.py  study_store.py
+     trainer/        trainer.py (Protocol)  remote_trainer.py (make remote-*)
+     evaluator/      evaluator.py  league_evaluator.py      (fixed code over the framework's measures)
+     diagnostician/  diagnostician.py  agent_diagnostician.py
+     crew/           crew.py  agent_crew.py
+     consultant/     consultant.py  league_consultant.py  __main__.py   (the command the agents run)
+     building/       builder.py  verifier.py  pair_registry.py  reward_shaper.py  shaper_verifier.py
+     applier/        option_applier.py  league_option_applier.py
+     reporter/       reporter.py  note_reporter.py
+     agent/          agent.py (Protocol)  agent_job.py  claude_code_agent.py   (for now: headless Claude Code)
+     prompts/        crew.md  diagnostician.md  reward_shaper.md  (prompts as files, not strings in code)
+   tests/                                        # mirrors src/; fakes for every protocol, no model, no trainer

~ packages/train/src/whitechapel/train/imitation/imitate.py   # the warm-up: run up to round k, then stop
~ packages/train/src/whitechapel/train/league/__main__.py     # its --rounds option
~ pyproject.toml                                               # the workspace gains packages/research
~ Makefile                                                     # research, research-answer, research-status
```

- **`research` depends on `train`,** never the other way round: the trainer knows nothing of the research around it, and the research loop knows no game.
- **One folder per component,** its protocol beside its first implementation; a second implementation is a file beside it, and a component with a choice by name gets a registry. The builder and verifier pairs have one from the start.
- **Any model with tool use can be an agent.** The agent components (the crew, the diagnostician, the consultant's free questions, the reward shaper) see only `Agent`:

  ```python
  class Agent(Protocol):
      def run(self, job: AgentJob) -> str          # the final answer: JSON its caller checks against its contract

  @dataclass(frozen=True)
  class AgentJob:
      prompt: Path                                 # the prompt file
      inputs: dict[str, str]                       # what the prompt is given: the briefing, the task, ...
      commands: list[str]                          # the commands it may run
      workdir: Path                                # where it works (a branch's checkout, for the builders)
      deadline: timedelta
  ```

  `ClaudeCodeAgent` is the first, because it is what we have; another model is another file beside it.

### Symmetric games (being designed; built first)

The framework is built around two different sides: the `Game` protocol declares two, and the league keeps a population, its runs and its matches per side. A symmetric game (chess) would run that way too, as two populations each learning from half the games. It should have one population whose players play both seats.

- **A seat is not a population.** A seat is a place at the table, what the game's rules know (White and Black; one side and the other of an asymmetric game). A population is a group of players the league trains, rates and mixes.
- **Asymmetric:** one population per seat, as the framework is today. **Symmetric:** one population for both seats: every match played from both seats, a learner trained on games from both seats, the equilibrium solved on one symmetric payoff table.
- **The game declares which, by a flag** (`Game.symmetric`, agreed): two-player games are the scope, so the framework derives the populations (one per seat, or one for both) and needs no general mapping. Everything above the game (the league, the warm-up, the deployment, the research loop) works in populations. The research loop's contracts already do.
- **Built first,** because the research loop's evaluator, consultant and option applier read the league: built on populations once, not on sides and again on populations.
- **The design is not bent to fit old leagues.** A league started before the change isn't resumed: what carries over is its networks, whose checkpoints a new league imports as it imports any earlier network. A game's own code doesn't change: its sides are its seats.

### The tool kit

Designed up front; a tool maker that writes new measurements when a question needs one comes later.

| Tool | The question it answers | Status |
|---|---|---|
| Trainer | run a warm-up round or a generation of a league with these options, here or on a cluster | built for one machine |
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

1. Symmetric games: seats and populations in the framework, with a small symmetric game for the tests.
2. Lifecycle events and the consultant's fixed queries.
3. The evaluation verdict: incumbent against candidate on each side's fixed opponents, with the sequential test.
4. The channel and the ledger.
5. The hypothesis step in advice mode on a live league: it decides and writes the ledger; a person applies.
6. The option applier.
7. The probes and the game validator as commands.
8. Population-based training.
9. Code changes at extension points, behind the gates.
10. The cluster backend.
11. The tool maker.

### Open questions

- What runs the agents between turns: a long-lived session woken by the channel, or a fresh one each turn reading the ledger.
- The fixed opponents for a game with no outside player: bots and frozen picks give a fixed scale, but no claim beyond them.
- The budget's unit and caps.
- How far a provisional decision or an ungated code change may run before a person sees it.
