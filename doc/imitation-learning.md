# Imitation learning: behavioural cloning and DAgger

How the warm-up (`doc/rl-review.md`, section 5) makes a network copy a teacher, why that copy can fall short, and how DAgger changes it. Everything below is generic: the trainer knows no game, and Whitechapel only illustrates.

**Terms.** The *teacher* is the policy being copied: a registered scripted policy or a checkpoint (a league's `teacher` role). The *student* is the new network. The *opponents* are the other side's pool.

## In short

- **Copying the teacher's own games is behavioural cloning, and the code does it correctly.** It is the standard first step of imitation learning, and the warm-up's first round.
- **Its limit is not a bug but what it trains on:** only positions the teacher reached. The student then plays positions it reached itself. The longer the game, the more this costs, and a teacher that sees what the student can't makes it worse.
- **DAgger fixes the "which positions" part:** the student plays, and the teacher labels the student's own positions. Behavioural cloning is DAgger's first round, so DAgger is the general method, not a Whitechapel workaround.
- **No imitation fixes the "what the student can know" part:** a student can't copy a teacher that sees hidden information. The league (PPO against real opponents) corrects that afterwards.

## 1. One round: behavioural cloning

*Behavioural cloning* (BC) is supervised learning on a teacher's recorded decisions: the input is what the student would observe, the label is the teacher's action.

### Recording: `Demonstrations.record` (`train/imitation/demonstrations.py`, `game_recorder.py`)

1. A `RecordingPlan` (`train/imitation/recording_plan.py`) says who plays the side, who labels its decisions, and against whom. In behavioural cloning the teacher both plays and labels: its own moves are the labels.
2. Game *g* is played on seed `seed + g`, the player against `opponents[g % len(opponents)]`: the opponents take turns, one per game. Each game is a `GameRecorder`, which makes its policies (`makePolicy`) and an env that runs whatever both sides' observations and every policy in it read (`Game.observationReads`, `Policy.reads`); for the police that includes the belief. The games play in worker processes, one per core, and the recording takes the first games in their order, so it is the same however many workers play it.
3. At each of the side's decisions, a coin with probability `keep` (from the game's own random stream) decides whether it is recorded. Unkept decisions are played but not stored. Whitechapel keeps every Jack decision and one police decision in four (`env/rl/whitechapel_game.py`: Jack 40k decisions, police 60k at `keep` 0.25, about 830 police games).
4. Per kept decision it stores:
   - the full observation the side sees, including the action mask and the **privileged part** (`PRIVILEGED`, the hidden truth only the critic reads; for the police, Jack's spot and hideout and the distances to them, `env/rl/observations/police_observation.py`);
   - the teacher's action (the label);
   - the **discounted return of the game played** from that decision on (`discountedReturns`), using the same outcome and shaping rewards the learner gets in training, each reward credited to the decision before it, at the side's γ (`game.defaultRewards().gamma(side)`).
5. It stops once `stage.decisions` are recorded (the last game's extra decisions are cut). Observations are stored as float16, half of float32's memory; a value above float16's range raises `ValueError`.

### Training: `imitate.learn` (`train/imitation/imitate.py`) and `Student` (`train/imitation/student.py`)

- `split` shuffles the recording and holds out 10% (`HOLDOUT`).
- A new network (actor and critic, `Checkpoint.new`, held by a `Student`) trains for `stage.epochs` (8) passes over the rest, in shuffled batches of 256, Adam at 1e-3, one optimizer for both.
- **Loss:** cross-entropy between the actor's logits (illegal actions masked) and the teacher's action, plus 0.5 × the MSE between the critic's value and the recorded return (`VALUE_WEIGHT`, PPO's weight). The actor copies the teacher's moves; the critic learns what the teacher's positions were worth.
- After each epoch, `agreement` measures how often the actor's likeliest action is the teacher's on the holdout.

### Judging: `_rates` and `ImitationResult.passed`

- The saved network and the teacher each play `evalGames` (100) games against each opponent, on the same seeds (`EVAL_SEED + 10_000·i`), averaged over the opponents.
- It **passes** when its rate is at least `passShare` (80%) of the teacher's. `Curriculum.run` (`train/curriculum/curriculum.py`) writes the verdict next to the network, in `training/curricula/<name>/<side>.txt`.
- `train/curriculum/stages.py` builds the stage from the league config: the side's `teacher`, the other side's `pool`, and the game's recording size (`Game.warmUp`). `SharedDemonstrations` records once for every candidate network that copies the same teacher (network selection).

## 2. Why that is standard, and where it breaks

BC treats each decision as an independent labelled example drawn from **the teacher's state distribution**: the positions the teacher's own play leads to. The student is then run on **its own** distribution. This mismatch is *distribution shift*.

- When the student errs once, it reaches a position the teacher never reached, so it was never trained there; its next error is more likely, and the errors compound.
- Ross & Bagnell (2010) bound it: with per-decision error ε on the teacher's distribution and T decisions a game, BC's cost can grow as **O(T²ε)**, where a learner trained on its own distribution grows as **O(Tε)**.
- **T is large here:** a police game is about 290 decisions (Jack's about 33). The police side is where BC is weakest.
- **The holdout can't show it.** The holdout is a random 10% of the teacher's own decisions, many from the same games as the training set, so its agreement measures the fit on the teacher's distribution. Only the student's own games show the shift: its win rate, or agreement measured on positions it reached.

## 3. A privileged teacher

A *privileged teacher* sees what the student can't: a hidden state, a simulator's truth, the opponent's cards. In Whitechapel it is the cheater (`env/rl/policies/police/cheater.py`): it reads Jack's true spot and hideout, posts the officers in order along Jack's shortest way home (the first at Jack, the last at the hideout), and arrests him when an officer is next to him. It wins every game. The police network sees only public evidence, the belief's marginals and the officers' positions. Copying such a teacher adds three problems to distribution shift.

How different the information makes the play (measured this week, ~1,700–2,000 move decisions each):

| Pair | Same move | Same search/arrest |
|---|---|---|
| heuristic and cheater | 16–18% | 60–67% |
| fast3's police mains and heuristic | 14–22% | 20% (gen. 1) to 48% (gen. 9) |
| fast3's police mains and cheater | 11–12% | not measured |
| chance (~13 moves, ~3.7 searches/arrests) | ≈ 8% | ≈ 27% |

On moves, the cheater mostly does what a belief-based player wouldn't; that is where the hidden truth matters.

### The shortcut

In the teacher's games, its pieces stand where the hidden truth puts them. The cheater's officers form a line from Jack to his hideout, so the formation itself, visible to the student, encodes the truth: the previous turn's line says where Jack was, and once officer 1 has moved this turn, officer 2's post follows from officer 1's. The student can then predict the teacher's next action from the formation, without inferring anything from the evidence. This is *causal confusion* (de Haan et al. 2019): the student learns a cue that correlates with the label in the teacher's games but doesn't cause it. In the student's own games the officers stand where its own play put them, the cue carries no truth, and the copy fails exactly where it looked best. It also inflates the holdout agreement.

### The critic

The recorded returns are the teacher's. The cheater wins every game, so the copied critic learns that every position is worth a win. The league's first PPO updates then judge the student's moves by a value that is wrong on every losing path, the opposite of what copying the critic is for (a sensible value from the start).

### The imitation gap

Even trained on its own positions, the student can only learn **the teacher's action averaged over what the hidden truth may be given its observation**: with cross-entropy, the best it can do is P(teacher's action | observation) = Σ over hidden states s of P(s | observation) · [teacher's action in s]. Two consequences:

- **No hedges:** with Jack equally likely in two places, the cheater goes to one or the other, and the student learns a split between the two; a move that covers both is never a label, because the cheater never needs it.
- **No information gathering:** the cheater never searches to find out where Jack is, so a search made to learn is never a label.

This is the *imitation gap* (Weihs et al. 2021, ADVISOR; Warrington et al. 2021, A2D, who adapt the teacher to the student's information instead). Chen et al. (2019, "Learning by Cheating") train a privileged agent first and then a student on its own positions, as DAgger does, and accept the gap. Here the **league corrects it**: PPO against real Jacks rewards the hedges and the searches that win, whatever the teacher did.

**The good side:** on the student's own positions, against the real opponents, imitating the cheater teaches the cheater's move weighted by where Jack really is given what the police see, learned from real Jacks' play. The belief is a rule-based particle filter whose move model assumes Jack heads home with some random steps, and real Jacks move outside it (48 games once logged "no particle consistent with a clue, skipping it"). The student sees the belief and the evidence, and its labels come from Jack's true position, so it can learn to correct the belief's biases from data.

## 4. DAgger

### The algorithm (Ross, Gordon & Bagnell 2011)

*DAgger* (Dataset Aggregation) trains the student on the positions it reaches itself, labelled by the teacher:

1. Round 1: the teacher plays; record its positions and actions; train the student on them (this is BC).
2. Round i > 1: play games where each decision is the teacher's with probability βᵢ and the student's otherwise. At every recorded position, ask the teacher what it would do and record that as the label, whoever played.
3. Add the new examples to everything recorded so far (aggregation), and train the student on the whole set.
4. Repeat for N rounds.

*β* is the share of decisions the teacher plays: β₁ = 1 (round 1 is the teacher's games). Ross et al. note that βᵢ = 0 after the first round works well in practice. With labels from the student's own distribution, the cost grows as O(uTε), linear in T, where u bounds how much one deviation from the teacher costs when the teacher takes over from there.

### How it works here

- **`ImitationStage.rounds`**, set per side by the league config's `teacher-rounds` (`train/side_roles.py`). 1 is behavioural cloning (section 1).
- **Round 1:** the teacher plays its games against the opponents (β₁ = 1).
- **Rounds 2…N:** the student, the network trained so far (saved, then played as a checkpoint), plays its own games against the same opponents: its `RecordingPlan` names the student as the player and the teacher as the labeller. At each kept decision the teacher is asked what it would do, on the position the student is in; that answer is the label, and the student's own action is the one played (β = 0). The teacher draws from a random stream of its own, so asking it changes nothing in the game.
- **Aggregation:** each round records the stage's `decisions` (each kept with probability `keep`) on seeds of its own (`ROUND_SEEDS` apart) and adds them to everything recorded so far. After each round the network trains on the whole aggregate, continuing from its weights. Each round holds out 10% of its own decisions to measure the agreement on, the student's latest positions; the round before's held-out decisions join the training.
- **The actor** learns the teacher's labels on every recorded position.
- **The critic** learns returns only from the games the student played (once there are any; `Demonstrations.judged`), because those are the student's own values. With one round it learns the teacher's returns, the only ones there are.
- **The evaluation and the verdict at the end** are those of section 1 (`_rates`, `passShare`).
- **Nothing in it names a game or a side.** The teacher is any registered policy or checkpoint (the league config's `teacher`). The only contract is that **a teacher can answer for any position the student reaches**: scripted bots and networks can. The env runs whatever the student, the teacher and the opponents read, so a teacher that reads the belief or the hidden truth answers as it would in its own game.

What it fixes, from section 3: the labels come on the student's own positions, where the formation no longer encodes the truth, so the shortcut stops paying; the critic learns the student's values, not the teacher's 100%. The imitation gap remains, by design, for the league.

### Costs

- **Each extra round plays the student's games**, as slow as any game with the belief: about the time of round 1's recording, per round. Measured on Whitechapel: the cheater labelling fast3's police pick, 400 decisions (about 6 games) in 20 seconds on 4 workers, so a police round of 60k decisions at `keep` 0.25 takes about half an hour on 8 cores.
- **A network student must be evaluated between rounds**: it plays forward at every decision, and the teacher answers at every kept one.
- **Only round 1 is the same for every student**, so `SharedDemonstrations` can share round 1's recording between candidate networks, not the later rounds.

## 5. Is DAgger the way, or a workaround?

**It is the general method.** Behavioural cloning is its first round; DAgger adds rounds when one isn't enough. A generic framework gets it once, in the warm-up, for every game.

**BC alone is enough when:**
- the teacher's and the student's state distributions stay close: the student copies the teacher nearly exactly, or the game recovers from small errors;
- games are short (Jack's ~33 decisions; the toy game);
- the student sees what the teacher sees (a network copying a network of the same side, a bot that reads only the side's information).

**DAgger is needed when:**
- games are long (the police's ~290 decisions);
- the student can't reproduce the teacher exactly (a smaller network, a teacher's rules a network fits only approximately);
- the teacher is privileged, so its own games hold cues the student's don't.

### Alternatives, and why not here

- **Kickstarting / policy distillation** (Schmitt et al. 2018; Rusu et al. 2016): add a term to the RL loss pulling the student towards the teacher on the student's own positions, decayed over training. It also trains on the student's distribution, but inside PPO's loss, and the framework never changes PPO's loss.
- **Learn the hidden-state estimate directly:** a supervised predictor of the hidden truth (Jack's spot from the evidence) fed to the policy. The privileged part could serve as its target, but it addresses the belief's biases, not the copying, and it adds a network input every game must define.

**DAgger fits the framework** because it lives entirely in the warm-up, before and outside PPO: it changes how the base networks are made, and the league starts from them as from any warm-up.

## 6. What to watch when it runs

Per round:

- **The student's agreement with the teacher on its own positions** (the new round's labels, before training on them): the honest measure of the copy, unlike the holdout of the teacher's games.
- **Its win rate against the opponents**, and **against the heuristic as a fair yardstick**: a privileged teacher's own rate (the cheater's 100%) is unreachable, so the pass mark of 80% of it says little; read it next to the heuristic's (58% against Jack's Nash mix, the rate fast3's police mains reach, 55–59%).
- **The critic's error on the student's games**: it should fall from the teacher's returns towards the student's.

## References

- Chen, Zhou, Koltun & Krähenbühl (2019). Learning by Cheating. CoRL.
- de Haan, Jayaraman & Levine (2019). Causal Confusion in Imitation Learning. NeurIPS.
- Ross & Bagnell (2010). Efficient Reductions for Imitation Learning. AISTATS.
- Ross, Gordon & Bagnell (2011). A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning (DAgger). AISTATS.
- Rusu et al. (2016). Policy Distillation. ICLR.
- Schmitt et al. (2018). Kickstarting Deep Reinforcement Learning. arXiv:1803.03835.
- Warrington, Lavington, Ścibior, Schmidt & Wood (2021). Robust Asymmetric Learning in POMDPs (A2D). ICML.
- Weihs, Jain, Salvador, Lazebnik, Kembhavi & Schwing (2021). Bridging the Imitation Gap by Adaptive Insubordination (ADVISOR). NeurIPS.
