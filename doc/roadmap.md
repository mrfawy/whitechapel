# Roadmap

What comes next for THOTH, the framework: the next steps in order, then the long-term directions. The design as it is now is the [learning design](learning-design.md); each game keeps its own open items in its package.

## Next, in order

1. **The first selections on srv:** `police-shapers-1` (no shaping, `pursuit`, `formation`), then `police-networks-1`: the selectors' first use on a real game ([Selectors](selectors.md#the-first-selections)). srv takes the current code (`make remote-push`, `remote-setup`) between selections.
2. **Connect Four, and symmetric games:** PettingZoo's `connect_four_v3` as a plug-in (`connectfour`: a thin `TurnBasedEnv` over it, its bots, a small board to watch and replay games), and the framework's support for symmetric games: one player for both seats, trained and evaluated from both. It is the first game the research loop learns from scratch.
3. **The research loop** (its own branch, [architecture](architecture.md#6-the-research-loop-parked)): rebased onto the above, its evaluator reconciled with the selectors' reports, its probes probes over traces.

**Later, not the highest priority:**
- **Runs that resume** from their last evaluation's checkpoint (its networks, optimiser and progress): for interruptible machines (spot VMs, notebook sessions) and long runs; small once the run drives its own epochs.
- **Selectors that propose their values:** Optuna's sampler and pruner as a selector's candidate source and stopping rule (a study is a selection, a trial a candidate's run, the trainer's evaluations reporting to the trial), instead of working through a list like a grid search; a refactor of the selector base, whose design leaves room for it (where candidates come from and when one stops are its parts). Worth it once a selection has many settings together, evaluations are large enough that a sampler doesn't chase one run's luck, and runs are fast enough for the tens of trials a sampler such as TPE needs.
- **A learning-rate kind,** with values from a range ([Selectors](selectors.md#adding-a-selector)).
- **A distributed trainer:** actors on many machines feeding one learner, in place of today's. The trainer is one component behind `train.run`, and how it parallelises (env workers on one machine, or actors on many) is its own concern.
- **Evaluation spacing for long leagues:** a run evaluates every `eval-every` decisions, and in a long league's long runs each evaluation costs tens of minutes; spacing them out as a run grows would keep patience's signal for less.
- **More than one teacher, as hypotheses for the crew** (not built: each waits for a concrete reason to test it, then a selection against a single teacher):
  - **A mixture of teachers:** `teacher` as weighted specs (`spec:weight`, parsed as opponents are), each game's teacher drawn by weight, who plays round 1's game and labels the DAgger rounds' positions; the teacher's evaluation one per teacher. The catch: the network sees only the position, so where teachers disagree it learns their weighted average, which can mix two plans move by move and play worse than either in a long, planned game; it helps when the teachers mostly agree. About a day's work, contained in the imitation package.
  - **A teacher per kind of decision:** a teacher for each of the game's decision kinds (`Game.actionKind`; for Whitechapel's police, the heuristic for moves and the cheater for searches and arrests), so each decision has one coherent teacher and nothing is averaged; one teacher plays the game, the others only label. A little less work than the mixture.

## Long-term directions

Once the next steps are done, the questions are of another kind. Richard Sutton's "The Bitter Lesson" (2019): over 70 years of AI, general methods that make use of more computation, **learning** and **search**, have beaten methods built on human knowledge of the domain. Built-in knowledge helps first, then plateaus, and even holds back the general methods, until more compute lets them take over. For the framework:

1. **Compute first.** Profile where a decision's time goes (the game, the networks' forward passes, the update), then speed up the largest share: a GPU for the learner, more and faster game workers, the distributed trainer. It speeds every other step, so it comes first.
2. **Learned components over built-in ones.** A game's hand-made pieces (a belief, shapers, critic features, scripted teachers) become priors the networks can lean on less: auxiliary heads that learn hidden facts, then memory (recurrent networks reading a game's history), then the built-in piece removed. Each built-in piece keeps a way to measure it removed, and stays only while removing it hurts.
3. **Search.** Planning at decision time with a learned model of what a side can't see (information-set Monte Carlo search; ReBeL and Student of Games for hidden-information games), then search as a teacher (expert iteration, as AlphaZero learns from its search).
4. **Fewer hand rewards and scripted pieces.** Ablations per shaper, and a league from `new` bases against one from warm-ups' networks, at equal experience.
5. **If self-play stalls:** methods made for it, R-NaD (DeepNash) or ReBeL.
