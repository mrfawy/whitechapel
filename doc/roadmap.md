# Roadmap

What comes next for THOTH, the framework: the next steps in order, then the long-term directions. The design as it is now is the [learning design](learning-design.md); each game keeps its own open items in its package.

## Next, in order

1. **The research agent on Connect Four** ([the research guide](research-guide.md)): a session that knows only the README's brief runs the guide's loop on Connect Four's study (`research/connect_four/`) from scratch, its jobs, benchmark measurements, leagues and promotions, and what it stumbles on is fixed in the guide and the tools; then it runs on the training machine, in a clone of its own.
2. **Whitechapel's study:** the research agent on `research/whitechapel/`, whose first comparisons are the representations (a history), the shapers (no shaping, `pursuit`, `formation`) and the police's network shape.

**Later, not the highest priority:**
- **Evaluations that play until they know:** today an evaluation and a benchmark measurement play a fixed number of games, often more than a clear difference needs. Two stopping rules, each played batch by batch up to a cap: a paired rule (two players on the same games until their difference is beyond the noise, or level within a margin: is the new agent better than the best?) and a precision rule (one rate until its noise is within a target: a benchmark member's score). Every run's evaluations and every measurement would cost only what its question needs, which a research agent running many jobs saves on each.
- **Decisions made of several commands:** a representation whose one decision makes several of the game's commands (the five officers' moves at once) or whose several steps make one (a factored action: card, then mode, then target), and with it the police choosing the order of their officers (rulebook p. 16), a change to Whitechapel's rules.
- **Runs that resume** from their last evaluation's checkpoint (its networks, optimiser and progress): for interruptible machines (spot VMs, notebook sessions) and long runs; small once the run drives its own epochs.
- **Jobs that propose their values:** Optuna's sampler and pruner adding a study's run jobs and stopping them (a trial a job, the run's evaluations reporting to it), instead of the research agent listing every value. Worth it once a comparison has many settings together, evaluations are large enough that a sampler doesn't chase one run's luck, and runs are fast enough for the tens of trials a sampler such as TPE needs.
- **A distributed trainer:** actors on many machines feeding one learner, in place of today's. The trainer is one component behind `train.run`, and how it parallelises (env workers on one machine, or actors on many) is its own concern.
- **Evaluation spacing for long leagues:** a run evaluates every `eval-every` decisions, and in a long league's long runs each evaluation costs tens of minutes; spacing them out as a run grows would keep patience's signal for less.
- **More than one teacher, as hypotheses for the research agent** (not built: each waits for a concrete reason to test it, then runs against a single teacher, on the benchmark):
  - **A mixture of teachers:** `teacher` as weighted specs (`spec:weight`, parsed as opponents are), each game's teacher drawn by weight, who plays round 1's game and labels the DAgger rounds' positions; the teacher's evaluation one per teacher. The catch: the network sees only the position, so where teachers disagree it learns their weighted average, which can mix two plans move by move and play worse than either in a long, planned game; it helps when the teachers mostly agree. About a day's work, contained in the imitation package.
  - **A teacher per kind of decision:** a teacher for each of the game's decision kinds (`Game.actionKind`; for Whitechapel's police, the heuristic for moves and the cheater for searches and arrests), so each decision has one coherent teacher and nothing is averaged; one teacher plays the game, the others only label. A little less work than the mixture.

## Long-term directions

Once the next steps are done, the questions are of another kind. Richard Sutton's "The Bitter Lesson" (2019): over 70 years of AI, general methods that make use of more computation, **learning** and **search**, have beaten methods built on human knowledge of the domain. Built-in knowledge helps first, then plateaus, and even holds back the general methods, until more compute lets them take over. For the framework:

1. **Compute first.** Profile where a decision's time goes (the game, the networks' forward passes, the update), then speed up the largest share: a GPU for the learner, more and faster game workers, the distributed trainer. It speeds every other step, so it comes first.
2. **Learned components over built-in ones.** A game's hand-made pieces (a belief, shapers, critic features, scripted teachers) become priors the networks can lean on less: auxiliary heads that learn hidden facts, then memory (recurrent networks reading a game's history), then the built-in piece removed. Each built-in piece keeps a way to measure it removed, and stays only while removing it hurts.
3. **Search.** Planning at decision time with a learned model of what a side can't see (information-set Monte Carlo search; ReBeL and Student of Games for hidden-information games), then search as a teacher (expert iteration, as AlphaZero learns from its search).
4. **Fewer hand rewards and scripted pieces.** Ablations per shaper, and a league from `new` bases against one from warm-ups' networks, at equal experience.
5. **If self-play stalls:** methods made for it, R-NaD (DeepNash) or ReBeL.
