# The universal trainer

A design to build: a system that does what a reinforcement-learning research team does for a game. It trains, checks by playing games whether a player got better, works out why or why not, decides what to try next, and repeats, until it has the strongest players it can make with its compute. It is for turn-based games of two sides, symmetric (both sides play by the same rules, as in chess) or asymmetric (each side has its own pieces, moves and goal). It builds on the framework's league ([the learning design](rl-review.md)) and its measurements ([Reading a league](diagnostics.md)).

**New to it? Start with [the research loop, simply](research-loop.md):** what it is for (taking the person out of the wait between generations, without changing how a league trains), who does what, and one shift step by step. This document is the full design.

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

Ideas tried: <count> · kept · discarded · being tested
```

So three things are new for a person: **the decision** (what was seen, what changed, what's expected, when it gives up), **the questions waiting**, each with what happens without an answer, and **the ideas tried**.

**Each side has its own yardstick.** In an asymmetric game a side is measured against fixed players of the other side, so each side's number is compared with itself over time, never with the other side's. In a symmetric game one pool of fixed players serves both, played from both seats.

## 2. Architecture (approved)

### Principles

- **Human plus agent.** LLMs can write code, but they can't yet decide well what should be built. So the human fixes what may not change (the harness) and the budget, and steers the research through the crew's instructions; within that, the agents may try anything.
- **A fixed harness, everything else fair game.** The game's rules, the evaluator and each population's fixed opponents are the ground truth, and no agent touches them. The training code and its settings (the networks, the rewards, PPO, the training loop, the league's configuration) are open to change.
- **Components are roles, not implementations.** Each has a job and a contract. Whether fixed code, one agent, a crew of agents or a human fills a role is a detail that can change over time.
- **Never wait for a human.** The human may answer and steer, but the system can't count on them being there.
- **Every decision rests on an evaluation,** judged by the trainer's noise rule (two standard errors), never on training rewards or a single run.
- **Simpler is better.** A small gain that adds much complexity isn't worth keeping; removing something for an equal result is a gain.
- **Everything is recorded:** what was tried, why, what it cost, and what came of it.

### Scope, for now

- **Turn-based games of two sides, where one side's win is the other's loss** (two-player zero-sum), symmetric or asymmetric.
  - **Asymmetric:** one population per side, as the league does today.
  - **Symmetric:** one population whose players play either seat. Built first (below, "Symmetric games").
- **The givens:** a game registered under the `Game` protocol: its environment (observations, the legal-action mask, the rules, the outcome), and optionally scripted bots, shapers and action kinds.
- **Not yet:** more than two players, or games that aren't zero-sum: they need other equilibria than the league's Nash mixes.

### The harness: what no agent changes

| Fixed | Why |
|---|---|
| **The game's rules,** including what each side may know | the game is the problem being solved, not a lever |
| **The evaluator and each population's fixed opponents** (with the league's verdicts the evaluator reads: their code, `train/matches/`, and the keys that set them, `pool-batch`, `pool-margin`, `pool-cap`) | the ground truth every change is judged by |
| **The research system itself** (the orchestrator, the gate, the store) | an agent can't loosen the checks on its own work |
| **The budget** | the human's to set |

Everything else is the editable scope: the training code and its configuration.

### The workflow

One turn of the loop is one unit of training: a warm-up round or a generation. The orchestrator calls each component in turn and records what it returns on the channel; components never call each other or watch the channel (the consultant aside, which the agents ask while they work).

```
 ┌──────────────────────────────── the channel (the record) ────────────────────────────────┐
 │ units done · verdicts · diagnoses · decisions · gate results · applied changes · answers │
 └──────────────────────────────────────────────────────────────────────────────────────────┘
     ▲ the orchestrator writes each component's result to it; it is the record and the resume point

 Trainer ──► Evaluator ──► Diagnostician ──► Crew ──► Gate ──► Applier ──► Trainer ...
    │                            │             │       │
    └──► Reporter                └─► Consultant ◄┘     └─ rejected: back to the crew
                                              Human: reads the note, answers questions
```

**The components (agreed).** Each is separate from the start, with a contract (what it reads, what it returns). What fills it can be switched later, one agent for a crew or one machine for a cluster, without the others noticing. For now each is filled with what the framework already has.

| Component | Its job | Reads | Returns | For now |
|---|---|---|---|---|
| **Orchestrator** | moves each turn through its fixed steps; decides nothing | the channel | | fixed code: a state machine |
| **Trainer** | runs the unit it is told (a warm-up round or a generation of a league) at a commit, then stops; judges nothing | the unit, the commit | its status | the framework's warm-up and league, on one machine |
| **Evaluator** | did a population's player get better? | the unit | a verdict per population | fixed code over the framework's measures |
| **Diagnostician** | why a population is or isn't improving | the consultant, the run diagnostics | findings | an agent reading the run diagnostics |
| **Consultant** | answers questions about the leagues, so nothing else reads their storage | questions | answers | fixed queries, an agent composing them |
| **Crew** | judges the trend, decides the next unit and what to change, and makes the change | verdicts, findings, the ledger, the answers, its instructions | a decision, and its commit | one agent |
| **Gate** | lets a change through only if it keeps the harness and the rules | the commit | accepted, or rejected with the reason | fixed checks |
| **Applier** | puts the accepted commit where the trainer runs, starts the next unit, checks it took | the decision | the change, confirmed | the existing commands |
| **Reporter** | the note after each unit | the unit's records | the note | fixed code |
| **Human** | sets the harness and the budget, edits the crew's instructions, answers questions | the notes, the questions | answers | a person, async |

**Trainer.** A glorified trainer: it runs a warm-up round or a generation of a league, as told, and stops. It judges nothing: not whether a warm-up is good enough, not whether a population has stalled. Where and how it runs (one CPU, one machine, a cluster of GPUs) is hidden behind one interface.

**Evaluator: the core of the feedback loop.** Every decision rests on whether a player got better.
- **It plays no games: it reads the league's verdict.** The league judges every generation itself ([The league, step by step](league-step-by-step.md), step 4), and its games are league matches the table and the plots count too, so nothing is played twice. The evaluator turns the recorded verdict into the loop's.
- **Better than whom:** after a generation, each population's new main (the candidate) against the best earlier main, the one with the highest worst case (the deployment pick's rule: the incumbent); in the first generation, with no earlier main, the candidate alone (level). After a warm-up round, the round's copy against the previous round's, by their agreement with the teacher on held-out decisions.
- **On what:** each population's fixed opponents, which never change, so strength sits on one scale across generations. Both players play the same games: the same opponents, seats and seeds.
- **Until the signal is clear, with a cap** (the paired rule, the match probe's, doc/diagnostics.md): a batch at a time (40 games each by default), it stops once the difference is beyond two standard errors either way (better or worse), or once the noise is below a margin (5 points) with no difference beyond it (level), or at the cap (400 games each: level, no difference worth finding). A clear answer costs few games; only close calls cost many, and never more than the cap. The batch, margin and cap are the league's config keys (`pool-batch`, `pool-margin`, `pool-cap`), fixed for a study (its `fixed-keys`).

**Diagnostician.** The run diagnostics and the probes, read as [Reading a league](diagnostics.md) explains, into plain findings for the crew.

**Crew.** After each unit's verdicts and findings, it judges the trend (still learning, or stalled), decides the next unit (another warm-up round up to the maximum, the first or next generation, a new league from an earlier checkpoint or a teacher, or stop), and what to change, if anything: any change in the editable scope, config or code, as one commit on the research branch. It writes the change itself or through coding sub-agents of its own (a reward shaper, say); that is its business. It is steered by **its instructions file**, which the human edits: the goal, the simplicity rule, what has worked elsewhere, ideas worth trying, and anything the human wants it to consider. The instructions hint; they don't limit. One agent or a crew of several: an implementation detail.

**Gate.** The one check every change passes before it trains, whatever it changed:
- **Inside the editable scope:** no file of the harness touched.
- **The repository's lint and tests pass,** the new code's tests included.
- **When rewards change, the shaping rules hold:** each shaper is a potential Φ of the state, paid as γΦ(after) − Φ(before), with Φ = 0 wherever a stretch of play ends, so shaping can't change which strategy is best; the outcome stays as it is and event rewards stay zero-sum; a lost game still totals negative for its loser; and a test exercises each new or changed shaper against these rules.
- **Rejected:** back to the crew with the reason.

**Keep or revert: the crew's call.** The crew settles each change it tried after the units it named (`judgedAfter`): kept, or discarded and reverted by its next change, with why. Nothing decides it automatically: the crew weighs the generation verdicts since the change against the trend before it (a league that still learns improves anyway), the findings and its probes, and tests a change directly with the match probe when it matters. Its reasons go on the ledger, where the human reads them in the notes.

**The orchestrator and the flow (agreed).** The order of a turn's steps is fixed; what a decision changes is not.
- **The skeleton, every unit:** unit done → evaluate and diagnose, side by side → decide (and make the change) → gate → apply and run the next unit → the note.
- **The orchestrator** is fixed code, a state machine: it calls each step's component, records its result, and moves on. Its place is read from the store, so after a crash it resumes where it was.
- **Every step has a time limit and a safe default** (the crew silent past its limit: the next generation unchanged, or during a warm-up the next round up to its maximum), so the trainer is never idle.
- **The trainer stays stopped until the change passes the gate or the crew gives up on it;** a rejection goes back to the crew with its reason.

**The study store (agreed).** A **study** is the whole research effort on one game, across every league it starts. It has a store of its own, a database through the ORM:
- **the channel:** an append-only log of every component's results, as the orchestrator recorded them;
- **the ledger:** one row per change: its commit, hypothesis, what it expects, when it gives up, and whether it was kept or discarded. Read before every decision, it stops the system repeating itself and lets a new session take over.

The leagues' own databases stay as they are, read only through the consultant: a study outlives any one league, and the trainer knows nothing about the research around it.

**The happy path of one unit (agreed):**

```mermaid
sequenceDiagram
    participant TR as Trainer
    participant T as Orchestrator
    participant S as Study store
    participant E as Evaluator
    participant D as Diagnostician
    participant Q as Consultant
    participant H as Crew
    participant G as Gate
    participant A as Applier
    participant R as Reporter
    T->>TR: status?
    TR-->>T: done (stopped)
    T->>S: unitDone
    par
        T->>E: evaluate the unit
        E->>Q: the league's verdicts
        E-->>T: verdict per population
    and
        T->>D: diagnose the unit
        D->>Q: the runs' records
        D-->>T: findings
    end
    T->>S: verdict, diagnosis
    T->>H: briefing: verdicts, findings, ledger, answers
    H->>Q: questions about the leagues
    H-->>T: decision, and its commit if it changes something
    T->>S: decision, ledger row, questions
    opt a change
        T->>G: check the commit
        G-->>T: accepted, or rejected with the reason (back to the crew)
        T->>S: gate result
    end
    T->>A: the decision
    A->>TR: run the next unit at this commit
    A-->>T: applied, confirmed in the run's settings
    T->>S: applied
    T->>R: write the note
```

**The human.** An intake at the start (the game, the budget, the fixed opponents, the crew's first instructions), then an async queue of questions with defaults, and the note after each unit.

### The contracts (agreed)

Kept to what a working system needs. Messages point to the framework's reports rather than copying them.

**A message:** `{id, at, kind, from, league, unit, number, payload}`
- `id`: increasing, so the order of messages is their order in time; `at`: when (UTC).
- `from`: the component whose result it records.
- `league`, `unit`, `number`: the unit of training it is about: `unit` is `warmupRound` or `generation`, `number` its number in that league.

| Kind | From | Payload | Meaning |
|---|---|---|---|
| `unitDone` | trainer | `{}` | the unit finished; the trainer is stopped |
| `verdict` | evaluator | per population: `{population, result, score, bestSoFar, noise}` | after a generation, `score` is the new main's win rate against the population's fixed opponents and `bestSoFar` the incumbent's on the same games (none in the first generation); after a warm-up round, the round's copy against the previous round's. `result` is `better` when `score − bestSoFar > noise`, `worse` when `bestSoFar − score > noise`, else `level` |
| `diagnosis` | diagnostician | `{findings, report}` | plain lines, and the path of the runs' diagnoses |
| `decision` | crew, or the orchestrator's default | `{judged, next, change, questions, probes, settled}` | `judged`: `learning` or `stalled`; `next`: `{league, unit}` to run, or `null` to stop; `change`: `{commit, hypothesis, expects, judgedAfter}` or `null`; `questions`: `[{text, default}]`; `probes`: the custom probes it made; `settled`: `[{commit, status, why}]`, its calls on changes it tried (`kept` or `discarded`) |
| `gateResult` | gate | `{commit, accepted, reason}` | `reason` when rejected |
| `applied` | applier | `{commit}` | the next unit runs at this commit, confirmed in what it runs |
| `note` | reporter | `{path}` | the unit's note, written |
| `stopped` | orchestrator | `{reason, retry}` | the line waits for the human; with `retry`, a failed unit runs again once answered |

A decision the orchestrator made (the crew silent, or its answer breaking the contract twice) carries `"default": true` and comes `from` the orchestrator. The human's answers aren't messages: they go to the question they answer.

**The study store:**

| Table | Columns | Meaning |
|---|---|---|
| `Message` | the message's fields | the channel; rows are only added |
| `LedgerEntry` | `commit, decidedAfter, hypothesis, expects, judgedAfter, status, judgement, provisional` | one per change; `status`: `testing`, `kept`, `discarded` or `crashed`; `provisional`: it rests on a question's default. Once its units are trained, the orchestrator keeps it if a population got better beyond noise since, and discards it otherwise; the crew reverts a discarded change |
| `QuestionRecord` | `askedAfter, text, default, answer, answeredAt` | `answer` empty until the human answers; the crew reads every answer in its briefing |

**Where the orchestrator is,** read from the latest unit's last messages:

| Last message | Next step |
|---|---|
| `applied`, or none yet | poll the trainer; on done, record `unitDone` |
| `unitDone` | evaluate and diagnose |
| `verdict` and `diagnosis` both in | decide |
| `decision` with a change | gate |
| `gateResult` rejected | decide again, with the reason |
| `decision` without a change, or `gateResult` accepted | apply, and run `next` |
| `note` | apply, and run `next`; with `next` null, stop |
| `stopped` | poll for an answer; then run the failed unit again, or decide again |

### Examples, for whoever implements it

A two-sided game, its populations `A` and `B`. Each example is one unit's messages, in order (`id`, `at` and `league` left out where they don't matter).

**1. A warm-up round: another round.**
```json
{"kind": "unitDone", "from": "trainer", "unit": "warmupRound", "number": 2, "payload": {}}
{"kind": "verdict", "from": "evaluator", "unit": "warmupRound", "number": 2, "payload": [
  {"population": "B", "result": "better", "score": 0.61, "bestSoFar": 0.55, "noise": 0.05}]}
{"kind": "decision", "from": "crew", "unit": "warmupRound", "number": 2, "payload": {
  "judged": "learning", "next": {"league": "l1", "unit": "warmupRound"}, "change": null, "questions": []}}
```
Round 2's copy beat round 1's beyond noise, so the crew runs round 3. Had it been `level`, or round 3 the maximum, `next` would be `{"league": "l1", "unit": "generation"}`.

**2. Still improving: the next generation, unchanged.**
```json
{"kind": "verdict", "from": "evaluator", "unit": "generation", "number": 3, "payload": [
  {"population": "A", "result": "better", "score": 0.58, "bestSoFar": 0.49, "noise": 0.07},
  {"population": "B", "result": "level",  "score": 0.52, "bestSoFar": 0.50, "noise": 0.07}]}
{"kind": "diagnosis", "from": "diagnostician", "unit": "generation", "number": 3, "payload": {
  "findings": ["A's runs end above their start", "B's runs move little and hold"],
  "report": "training/leagues/l1/report/runs.txt"}}
{"kind": "decision", "from": "crew", "unit": "generation", "number": 3, "payload": {
  "judged": "learning", "next": {"league": "l1", "unit": "generation"}, "change": null, "questions": []}}
{"kind": "applied", "from": "applier", "unit": "generation", "number": 3, "payload": {"commit": "9c01d2e"}}
```

**3. Stalled: a change, kept.**
```json
{"kind": "diagnosis", "from": "diagnostician", "unit": "generation", "number": 5, "payload": {
  "findings": ["B's runs change their likeliest move on 45% of positions and win no more"],
  "report": "training/leagues/l1/report/runs.txt"}}
{"kind": "decision", "from": "crew", "unit": "generation", "number": 5, "payload": {
  "judged": "stalled", "next": {"league": "l1", "unit": "generation"},
  "change": {"commit": "a41f7b0", "hypothesis": "B's updates follow noise: smaller steps from more games",
             "expects": "B's runs end 7+ points above their start", "judgedAfter": 2},
  "questions": []}}
{"kind": "gateResult", "from": "gate", "unit": "generation", "number": 5, "payload": {
  "commit": "a41f7b0", "accepted": true, "reason": ""}}
{"kind": "applied", "from": "applier", "unit": "generation", "number": 5, "payload": {"commit": "a41f7b0"}}
```
`LedgerEntry`: `{commit: "a41f7b0", league: "l1", unit: "generation", number: 5, hypothesis: ..., expects: ..., judgedAfter: 2, status: "testing", provisional: false}`. After generations 6 and 7, the crew settles it: if B's verdicts rose beyond the noise and beyond B's trend before the change, `kept`, with that reason; if not, `discarded`, and its next change reverts the commit.

**4. A reward change the gate rejects once.**
```json
{"kind": "decision", "from": "crew", "unit": "generation", "number": 7, "payload": {
  "judged": "stalled", "next": {"league": "l1", "unit": "generation"},
  "change": {"commit": "4f2a9c1", "hypothesis": "B doesn't learn to block A's goal: shape B by the distance to A's shortest way there",
             "expects": "B's score up beyond noise", "judgedAfter": 2}, "questions": []}}
{"kind": "gateResult", "from": "gate", "unit": "generation", "number": 7, "payload": {
  "commit": "4f2a9c1", "accepted": false, "reason": "the new potential isn't 0 at the end of the game"}}
{"kind": "decision", "from": "crew", "unit": "generation", "number": 7, "payload": {
  "judged": "stalled", "next": {"league": "l1", "unit": "generation"},
  "change": {"commit": "5b3e0d8", "hypothesis": "the same, its potential 0 wherever play ends",
             "expects": "B's score up beyond noise", "judgedAfter": 2}, "questions": []}}
{"kind": "gateResult", "from": "gate", "unit": "generation", "number": 7, "payload": {
  "commit": "5b3e0d8", "accepted": true, "reason": ""}}
```

**5. A new league from an earlier checkpoint.**
```json
{"kind": "decision", "from": "crew", "unit": "generation", "number": 9, "payload": {
  "judged": "stalled", "next": {"league": "l2", "unit": "warmupRound"},
  "change": {"commit": "c7d2a19", "hypothesis": "l1's B population has narrowed; a fresh league whose B copies l1's best escapes it",
             "expects": "l2's B beats l1's best B beyond noise", "judgedAfter": 3}, "questions": []}}
```
The commit adds `l2`'s config (A starts from l1's pick, B copies l1's pick as its teacher); from then on the messages carry `"league": "l2"`.

**6. Something only the human can give: a question with a default.**
```json
{"kind": "decision", "from": "crew", "unit": "generation", "number": 11, "payload": {
  "judged": "stalled", "next": {"league": "l2", "unit": "generation"}, "change": null,
  "questions": [{"text": "A bigger network for B needs about twice the compute per generation. Raise the budget?",
                 "default": "keep the budget; try smaller changes first; ask again after generation 13"}]}}
```
The budget is the human's, so the crew asks and carries on with the default. When an `answer` arrives, the crew reads it in its next briefing.

**7. The crew is silent past its time limit.**
```json
{"kind": "decision", "from": "orchestrator", "unit": "generation", "number": 12, "payload": {
  "judged": "learning", "next": {"league": "l2", "unit": "generation"}, "change": null, "questions": []}}
```
The orchestrator records the safe default as the decision, so the trainer never waits, and the note says so.

### Symmetric games (agreed; built first)

The framework is built around two different sides: the `Game` protocol declares two, and the league keeps a population, its runs and its matches per side. A symmetric game (chess) would run that way too, as two populations each learning from half the games. It should have one population whose players play both seats.

- **A seat is not a population.** A seat is a place at the table, what the game's rules know (White and Black; one side and the other of an asymmetric game). A population is a group of players the league trains, rates and mixes.
- **Asymmetric:** one population per seat, as the framework is today. **Symmetric:** one population for both seats: every match played from both seats, a learner trained on games from both seats, the equilibrium solved on one symmetric payoff table.
- **The game declares which, by a flag** (`Game.symmetric`, agreed): two-player games are the scope, so the framework derives the populations (one per seat, or one for both). Everything above the game (the league, the warm-up, the deployment, the research loop) works in populations.
**Populations, named uniformly (agreed).** A population is `player`, qualified by its seat when it plays only one seat:

| Game | Populations | Config tables | Deployed |
|---|---|---|---|
| asymmetric (seats `jack`, `police`) | `player.jack`, `player.police` | `[player.jack]`, `[player.police]`, `[player.police.ppo]` | `deploy/player.jack.pt`, `deploy/player.police.pt` |
| symmetric (seats `white`, `black`) | `player` | `[player]`, `[player.ppo]` | `deploy/player.pt` |

- **Seats stay the game's:** observations, moves and results refer to them, a match records who sat where, and a report may split a population's results by seat (the first move's advantage). The observation tells a player its seat, so one network can play each seat its own way.
- **The config is per population:** its pool (its fixed opponents, played from every seat it holds), teacher, budgets, PPO and networks. No per-seat settings for a symmetric game: one network plays both.
- **Each population's table is complete in itself:** no shared defaults under `[player]` for an asymmetric game.

**The control flow (agreed).** One new idea, `Population`, and one function that replaces `side.opponent` everywhere above the game: `population.opponents()`, the population it trains and is rated against: the other one in an asymmetric game, **itself** in a symmetric one (self-play). `+` new, `~` changed:

```
~ core/game.py          Game.symmetric: bool                          (+)
+ core/population.py    Population: name, seats                        # one seat (asym) or both (sym)
+                         .opponents(game) → Population                # asym: the other one; sym: itself
+                         populationsOf(game) → tuple[Population, ...] # asym: player.<seat> each; sym: player
~ core/episode_end.py   winner: Side | None                            # a draw: None, counted as half a win

  a training run
~ SingleAgentEnv(game, population, opponents)
~   reset(): seat = the population's seats, alternated per episode     # asym: always its one seat
~            opponent = the mix's next player, made for the other seat
    step(): unchanged

  a match between two players
~ asym: first plays seat 0, second seat 1                               # as today
~ sym:  half the games each way round, the seeds paired                # the seat's advantage cancels
~ MatchTotals: a player's wins over every seat it played               # not inferred from "first"

  the equilibrium
~ MetaGame(rows = a population's players, columns = its opponents' players)
~   asym: rectangular, two mixes                                        # as today
~   sym:  square and antisymmetric, one mix                             # the same LP solves it

  a generation of the league
~ for population in populationsOf(game):                                # was: for side in game.sides
~   main, exploiters: opponents from population.opponents()            # was: side.opponent
~   deployment: one pick per population
```

- **The registry:** a player's, a run's and an equilibrium's key is their population; a match keeps its two seats (`first`, `second`).
- **A checkpoint** records its population and may play any of its seats.
- **Draws are in scope:** a game may end with no winner, counted as half a win in every rate.

**The file tree (agreed).** `+` new, `~` changed, `→` renamed; about 80 files change:

```
core
+  population.py                     Population, populationsOf(game)
~  game.py                           + symmetric
~  episode_end.py                    winner: Side | None (a draw)
   side.py, policy_registry.py       unchanged: seats, and bots per seat (a symmetric game registers each bot for both)

agents (3)
~  checkpoint.py                     records its population, not its side
~  trained_policy.py, make_policy.py play any seat of the checkpoint's population

train: the learner (~10)
~  single_agent_env.py               the seat alternates per episode; the opponent made for the other seat
~  train_config.py, train.py         --population instead of --side
~  envs.py, policy_mix.py, parallel_runs.py, learner.py, run_outputs.py, ppo_options.py
~  tally.py, win_record.py, evaluation_tracker.py      draws count half

train: matches (4)
~  matches/matches.py, matches/match_job.py           a symmetric pair plays both seat orders, seeds paired
~  showdown.py                       one pick per population
~  diagnostics/run_probe.py

train: league (~30)
→  population.py → roster.py         Roster: the league's players and the equilibrium over them
~  models/player.py, best_response.py, benchmark_match.py, generation.py   keyed by population
→  side_equilibrium.py → population_equilibrium.py
→  league_side.py → league_population.py             [player.<seat>] or [player] tables
→  ../side_roles.py → ../population_roles.py
~  match_totals.py                   a player's wins over every seat it played
~  ../nash.py, meta_game.py, equilibrium.py          square table for a symmetric population
~  league.py, learner_slot.py, matchmaker.py, opponent_mix.py, player_records.py,
   generation_records.py, deployment.py, standings.py, progress.py, progress_plots.py,
   league_curves.py, diagnostics.py, league_config.py, __main__.py
~  config/league.toml                [player.jack], [player.police], [player.police.ppo], ...

train: warm-up and imitation (~13)
~  curriculum/*, imitation/*         a symmetric teacher is recorded from both seats into one dataset

train: network selection (~10)
~  network_select/*                  one candidate set and a square table for a symmetric population
→  side_table.py → population_table.py

toy: Connect Four, the symmetric test game (draws included)
+  connect_four/connect_four_game.py, connect_four_env.py, connect_four_board.py,
   connect_four_graph.py (the 7×6 grid as a graph), bots (random; greedy: win if it can, block if it must)
                                     registered as "connect_four"; the asymmetric toy game stays

env (Whitechapel)
~  rl/whitechapel_game.py            symmetric = False; nothing else: its sides are its seats

docs
~  doc/rl-review.md, doc/training-manual.md, doc/imitation-learning.md, doc/diagnostics.md
```

**The signatures (agreed).** `+` new, `~` changed:

```python
# core
class Game(Protocol):
+   @property
+   def symmetric(self) -> bool: ...
    # unchanged, per seat: sides, side(name), warmUp(side), observationReads(side), graph(side), actionKind(...)

+ @dataclass(frozen=True)
+ class Population:
+     name: str                                   # "player", or "player.<seat>"
+     seats: tuple[Side, ...]                     # both seats, or its one
+     def opponents(self, game: Game) -> "Population": ...   # asym: the other population; sym: itself

+ def populationsOf(game: Game) -> tuple[Population, ...]: ...
+ def populationOf(game: Game, seat: Side) -> Population: ...       # who plays this seat
+ def population(game: Game, name: str) -> Population: ...          # ValueError for a name the game doesn't have

~ @dataclass(frozen=True)
~ class EpisodeEnd:
~     winner: Side | None                        # None: a draw
      hits: frozenset[str] = frozenset()
~ # every rate counts a draw as half a win: (wins + draws / 2) / games

# train: the learner
+ class Opponents(Protocol):                      # what a learner plays against, for whichever seat it leaves
+     def next(self, seat: Side, rng: random.Random) -> Policy: ...  # a policy made for `seat`
~ class SingleAgentEnv(gymnasium.Env):
~     def __init__(self, game: Game, population: Population, opponents: Opponents, settings: EnvSettings): ...
~     # reset(): its seat alternates over population.seats; the opponent is opponents.next(the other seat)
~     # ValueError when a symmetric game's seats differ in observation or action space

# train: matches (unchanged; a symmetric pair becomes two jobs, the seats swapped, the seeds the same)
  @dataclass(frozen=True)
  class MatchJob: firstSpec: str; secondSpec: str; games: int; seed: int
~ # Match (the registry) + draws: int

# train: the equilibrium
~ class MetaGame:
~     @classmethod
~     def of(cls, players: list[Player], opponents: list[Player], matches: list[Match]) -> "MetaGame": ...
~     # symmetric: players is opponents, the table square; a win rate is over both seat orders
~     def solve(self) -> Equilibrium: ...                       # one mix per population
-     def isRow(self, player: Player) -> bool: ...               # gone: a player's population says where it plays

# agents
~ @dataclass
~ class Checkpoint:
~     population: str                            # was: side
      network: NetworkSpec; actor: dict[str, Any]; critic: dict[str, Any]; meta: dict[str, Any]
~ class TrainedPolicy:
~     def __init__(self, game: Game, path: str | Path, seat: Side, *, greedy: bool = False, seed: int = 0): ...
~     # ValueError when `seat` isn't one of its checkpoint's population's seats
  def makePolicy(game: Game, seat: Side, spec: str, *, greedy: bool = False) -> Policy: ...   # unchanged
```

- **Built first,** because the research loop's evaluator, consultant and applier read the league: built on populations once, not on sides and again on populations.
- **The design is not bent to fit old leagues.** A league started before the change isn't resumed: what carries over is its networks, whose checkpoints a new league imports as it imports any earlier network. A game's own code doesn't change: its sides are its seats.

## 3. Program design (approved)

### Pull, with one caller (agreed)

- **The orchestrator is the only caller and the only writer.** It calls each component through its interface; the component returns a typed result; the orchestrator writes it to the store. Nothing subscribes to the channel: the orchestrator's loop is the only thing that moves.
- **Every slow call has a deadline:** an agent is a subprocess with its step's time limit (past it, the safe default), and so is each of the gate's checks (past it, a rejection); the evaluator and the reporter read records and are quick.
- **The trainer is polled:** `start()` returns once the unit runs; the orchestrator calls `status()` every few minutes (a config key) until it is done or failed.
- **The human is polled too:** answers go into the store by a command (`make research-answer`); the crew finds them in its briefing; a stopped line polls the store for them.
- **The consultant is the exception:** the agents ask it while they work, as a command they may run; it only reads.

### The control flow (agreed)

`+` new code, `~` a change to existing code:

```
+ python -m whitechapel.research --study <name>
+ Orchestrator.run()
+   loop:
+     turn = Turn.of(store.latestUnit())                    # where we are, from the last messages
+     turn.next:
+       "await"  → trainer.status(unit) every few minutes until done or failed
+                   → store.post(unitDone)
+       "assess" → in parallel:
+                   evaluator.evaluate(unit)      → store.post(verdict)
+                   diagnostician.diagnose(unit)  → store.post(diagnosis)
+       "decide" → crew.decide(briefing)                    # makes its commit; JSON checked against the contract
+                   → store.post(decision), store.addLedgerEntry(), store.addQuestions()
+       "gate"   → gate.check(commit)            → store.post(gateResult)
+       "apply"  → applier.apply(decision)
+                   → trainer.start(next unit, commit)
+                   → trainer.recordedCommit(next unit) == commit → store.post(applied)
+       "report" → reporter.note(unit)                       # the note, beside the framework's reports
+       "stopped"→ poll the store for an answer or a new decision

+ RemoteTrainer (for now): make remote-push, remote-setup, remote-league
~   league: --generations already stops after N; the applier passes done + 1
~   warm-up: + run up to round k, then stop
```

**Failures (agreed):**

| Failure | Handling |
|---|---|
| a component's answer breaks the contract (an agent's JSON doesn't parse, a field is missing) | asked once more, with the error; then the safe default, and the note says so |
| a step runs past its time limit | the safe default |
| the gate rejects | back to the crew with the reason |
| a unit crashes on a change | the change is reverted, its ledger row `crashed`, and the crew decides again |
| the trainer's machine fails (ssh down, a disk full) | stop: a question to the human with the error, and wait |
| a bug in the orchestrator | fail fast: it crashes, and resumes from the store when restarted |

### The interfaces (agreed)

All results are frozen dataclasses.

```python
class Trainer(Protocol):
    def start(self, unit: Unit, commit: str) -> None                 # returns once running
    def status(self, unit: Unit) -> TrainerStatus                     # running | done | failed(reason)
    def recordedCommit(self, unit: Unit) -> str | None                # None until its first run logs it

class Evaluator(Protocol):
    def evaluate(self, unit: Unit) -> list[Verdict]                    # one per population

class Diagnostician(Protocol):
    def diagnose(self, unit: Unit) -> Diagnosis

class Crew(Protocol):
    def decide(self, briefing: Briefing) -> Decision                   # its change already committed

class Gate(Protocol):
    def check(self, commit: str) -> GateResult                         # accepted, or the reason

class Applier(Protocol):
    def apply(self, unit: Unit, commit: str) -> Applied                # starts the unit at the commit, confirms it

class Reporter(Protocol):
    def note(self, unit: Unit) -> Path

class Consultant(Protocol):                                            # asked by the agents while they work
    def ask(self, question: str) -> str
```

### The core types (agreed)

What the interfaces pass around, each a frozen dataclass or a `str` enum in `contracts/`:

```python
class UnitKind(str, Enum):   warmupRound = "warmupRound"; generation = "generation"
class Result(str, Enum):     better = "better"; level = "level"; worse = "worse"
class Trend(str, Enum):      learning = "learning"; stalled = "stalled"

@dataclass(frozen=True)
class Unit:          league: str; kind: UnitKind; number: int

@dataclass(frozen=True)
class Verdict:       population: str; result: Result; score: float; bestSoFar: float | None; noise: float
                     # bestSoFar None: nothing to compare with yet; result is then level

@dataclass(frozen=True)
class Diagnosis:     findings: list[str]; report: Path | None       # None: no runs to diagnose (a warm-up round)

@dataclass(frozen=True)
class Change:        commit: str; hypothesis: str; expects: str; judgedAfter: int   # units before keep or revert

@dataclass(frozen=True)
class Question:      text: str; default: str

@dataclass(frozen=True)
class Decision:      judged: Trend; next: Unit | None               # None: stop this line
                     change: Change | None                           # None: run next unchanged
                     questions: list[Question]

@dataclass(frozen=True)
class GateResult:    commit: str; accepted: bool; reason: str        # reason empty when accepted

@dataclass(frozen=True)
class Applied:       unit: Unit; commit: str

@dataclass(frozen=True)
class TrainerStatus: state: TrainerState; reason: str                # running | done | failed; reason when failed

@dataclass(frozen=True)
class Briefing:      unit: Unit; verdicts: list[Verdict]; diagnosis: Diagnosis
                     ledger: list[LedgerEntry]; answers: list[Answer]
                     rejected: GateResult | None                     # the gate's reason, when deciding again
```

`population` is a plain string: the research loop knows no game; the evaluator checks it against the game's populations.

**Any model with tool use can be an agent.** The agent components (the crew, the diagnostician, the consultant's free questions) see only `Agent`:

```python
class Agent(Protocol):
    def run(self, job: AgentJob) -> str          # the final answer: JSON its caller checks against its contract

@dataclass(frozen=True)
class AgentJob:
    instructions: Path                           # its instructions file (the crew's: edited by the human)
    inputs: dict[str, str]                       # what it is given: the briefing, ...
    commands: list[str]                          # the commands it may run
    workdir: Path                                # where it works (the research branch's checkout, for the crew)
    deadline: timedelta
```

`ClaudeCodeAgent` is the first, because it is what we have; another model is another file beside it.

### The file layout (agreed)

It follows the repository's conventions (`doc/guidelines.md`). `+` new, `~` changed:

```
+ packages/research/                              # the research loop: one job, a new package
+   pyproject.toml                                # depends on core, train (the leagues' registries), sqlalchemy
+   config/research.toml                          # the study, poll interval, time limits, budget, the harness's paths
+   src/whitechapel/research/
+     __main__.py                                 # python -m whitechapel.research: run, --answer, --status
+     orchestrator.py                             # Orchestrator: the loop
+     turn.py                                     # Turn: the next step, read from the last messages
+     research_config.py                          # ResearchConfig: settings, each with option()
+     contracts/                                  # one frozen dataclass or enum per file
+     store/                                      # the study store: one ORM model per file
+       message.py  ledger_entry.py  question.py  study_store.py
+     trainer/        trainer.py (Protocol)  remote_trainer.py (make remote-*)
+     evaluator/      evaluator.py  league_evaluator.py
+     diagnostician/  diagnostician.py  agent_diagnostician.py
+     consultant/     consultant.py  league_consultant.py  __main__.py   (the command the agents run)
+     crew/           crew.py  agent_crew.py
+     gate/           gate.py  scope_check.py  shaping_check.py
+     applier/        applier.py  league_applier.py
+     reporter/       reporter.py  note_reporter.py
+     agent/          agent.py (Protocol)  agent_job.py  claude_code_agent.py   (for now: headless Claude Code)
+     instructions/   crew.md  diagnostician.md   (the agents' instructions; the human edits crew.md to steer)
+   tests/                                        # mirrors src/; fakes for every protocol, no model, no trainer

~ packages/train/src/whitechapel/train/imitation/imitate.py   # the warm-up: run up to round k, then stop
~ packages/train/src/whitechapel/train/league/__main__.py     # its --rounds option
~ pyproject.toml                                               # the workspace gains packages/research
~ Makefile                                                     # research, research-answer, research-status
```

- **`research` depends on `train`,** never the other way round: the trainer knows nothing of the research around it, and the research loop knows no game.
- **One folder per component,** its protocol beside its first implementation; a second implementation is a file beside it, and a component with a choice by name gets a registry.

### The tool kit

What the components use, designed up front; a tool maker that writes new measurements when a question needs one comes later.

| Tool | The question it answers | Status |
|---|---|---|
| Trainer | run a warm-up round or a generation of a league | built for one machine (`LocalTrainer`: the league's own command, detached, polled by its exit file) |
| Matches and showdown | how do these players do against each other | built, for both kinds of game |
| Fixed-opponent rating | how strong is a population's player on a scale that never moves | built (the summary's fixed pool; the league's verdicts on it) |
| Stopping rules: the paired test and the precision rule | is this candidate better than the incumbent, how good is this player, in as few games as possible, never more than a cap | built (`train/matches/`): every evaluation game of the league plays by them (the generations' and the runs' verdicts, the table, the benchmarks, the probes), and `python -m whitechapel.train.diagnostics.match_probe` |
| Run diagnostics | did a run move its policy, how, and did its critic know anything | built |
| The probes | the diagnostician's and the crew's questions: is it learning, can a position predict the outcome, does a change help, what did a network learn or forget, what does each reward pay | built (doc/diagnostics.md, "The probes"); custom probes the crew makes are recorded for the framework to take in |
| Network selection | which network shape learns best on equal experience | built, for both kinds of game |
| Shaping check | does a reward change keep the shaping rules | built: the gate asks for a test with every reward change, and the tests hold the rules |
| Consultant queries | standings, summary, runs, warm-up rounds, ledger, custom probes | built (`python -m whitechapel.research.consultant <query>`) |

### What is built

Symmetric games (seats and populations through the framework, Connect Four as the test game), warm-up rounds saved to disk and run one at a time, the study store, the orchestrator, and every component in its first form: the local trainer and the applier, the evaluator (reading the league's verdict, played until the signal is clear, with a cap), the probes, the consultant, the diagnostician, the crew (one Claude Code agent with its instructions), the gate, the reporter, and the human's commands. Every component has tests with the others stood in for; the orchestrator's run a whole turn with fakes.

Not yet, by design: a cluster backend (the trainer's interface leaves room for one) and the tool maker (the crew's custom probes, recorded, show which tools the framework still lacks).

### Running it (agreed)

- **The loop runs on the training machine,** next to the trainer, always on (for now srv: the trainer runs its league there directly). The agents' model command is installed and logged in there once.
- **Each agent works in its own checkout of the research branch, unrestricted:** the gate is the check on everything it changes.
- **The budget is the training machine, full time.** Anything beyond it (a GPU, a bigger machine) goes to the human's queue.
- **Taking over a league:** a running league stops at a unit's end, and a new league starts on this code from the old one's best networks, imported as any earlier network; the loop drives it from its first unit (a warm-up round when it has a warm-up, else its first generation). fast5 takes over fast4 this way (packages/train/config/league.toml, packages/research/config/research.toml).
- **On the training machine,** the loop has a git clone of its own beside the league's folder (`make remote-research-setup` sends this branch as a git bundle, so the machine needs no access to GitHub), its `training/` linked to the league's. The study's two working copies (the crew's, on the research branch; the trainer's, at the running unit's commit) are under `training/research/<study>/`, with its store, notes and units' logs. `make remote-research` starts the loop in tmux; `make remote-research-status` and `make remote-research-answer` are the human's side.
- **Agents start fresh every call,** given their briefing and the ledger: the ledger, not a long-lived session, is the memory.

### Open questions

- The fixed opponents for a game with no outside player: bots and frozen picks give a fixed scale, but no claim beyond them.
