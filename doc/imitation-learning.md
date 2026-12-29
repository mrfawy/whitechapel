# Imitation learning

Every league side starts from a **base**: the network every learner of that side starts from. A new network with random weights almost never wins against decent opponents, so it gets no outcome to learn from. A **warm-up** solves this by **imitation**: a new network first learns to play like a **teacher**, and reinforcement learning (the league) then improves on it. AlphaStar starts its agents the same way.

Imitation is one of a training run's two objectives ([runs](runs.md#how-a-run-trains-and-ends)): an **imitate run** changes its side's network by copying the teacher, where a ppo run learns from playing. A warm-up is an imitate run by hand, `make train GAME=whitechapel` with `objective = "imitate"` (`research/whitechapel/warm-up.toml` is one); its last network (`last.pt`) is what a league side's `base` names.

Everything here is generic: the trainer knows no game. The teacher is any policy a game registers (a scripted bot) or a checkpoint (an earlier league's network).

## The words

- **Teacher:** whatever the student imitates, any policy: a scripted bot, an earlier network, or a bot that plays with information the student doesn't have. A league config names it by its registered name (`evasive`, `cheater`, `oracle`, ...) or by a checkpoint.
- **Student:** the new network.
- **Opponents:** the run's training opponents, played in turn: strong players, so the teacher shows how to play against them.
- **Label:** the teacher's choice at a position, what the student learns to predict.

## One round: copying the teacher's games

The teacher plays whole games against the opponents. At each of the side's decisions we record what the side saw and what the teacher did. The student then learns, by supervised learning, to pick the teacher's action from what it sees (the actor), and to predict how the game went from there (the critic). This is **behavioural cloning**.

A student whose network has auxiliary heads also learns their targets from the recording's truth, in the same pass ([Auxiliary heads](auxiliary-heads.md), "In the warm-up").

Its weakness is that the student only ever trains on positions the *teacher* reached. Once it plays itself, a small mistake leads to positions it never saw, and in long games those mistakes add up. The more the student's play differs from the teacher's, the sooner that happens.

## More rounds: DAgger

DAgger (Ross, Gordon & Bagnell, 2011) fixes which positions the student learns from:

1. Round 1 is behavioural cloning, as above.
2. In each later round the **student plays** its own games, and at each of its decisions the **teacher says what it would do**. That answer is the label; the student's own move is the one played.
3. Each round's recording is added to the earlier ones, and the student trains on all of it.

The student so learns on the positions it actually reaches. The critic learns from the student's own games, so it judges positions by how the student plays, not the teacher. Behavioural cloning is just DAgger with one round, so DAgger is the general method, not a special case for one game or one kind of teacher. Extra rounds pay off most when the games are long, or when the student can't play exactly like the teacher.

**How many rounds:** as many as keep the student getting better at what matters, playing. The rounds stop by the rule that stops a PPO run (`train/patience.py`, [runs](runs.md#how-a-run-trains-and-ends)), with a round in place of an evaluation's stretch of decisions:
1. The start network (a new network, or the run's `start`) is evaluated first: it is the first **reference**.
2. After each round, its network is evaluated (below). It **gains** if its win rate is above the reference's by more than two standard errors of their difference, and then becomes the reference.
3. Once `patience` rounds in a row (3 by default) gain nothing, there are no more rounds.

The reference is the last gain, not the best rate seen, so slow, steady gains add up and a lucky round raises no bar. Which positions a round records doesn't depend on how many rounds there will be: round 1 the teacher's own games, every later one the student's, as DAgger's simplest schedule. The best round's network is kept (`best.pt`), as DAgger keeps the best of its rounds on validation.

**How many epochs a round:** at most 8, and fewer once they stop improving (*early stopping*): a round stops after 2 epochs in a row that improve neither the agreement with the teacher nor the critic's error beyond noise, on decisions held out from the newest games. **Noise** is the trainer's one rule, two standard errors.

The cost: each round plays as many games again, and trains on everything recorded so far, so later rounds take longer, and it keeps every round's recording in memory; a run ends `patience` rounds after its last gain.

**Evaluated before the first round and after each:** the start network, then the network of each round is the run's last checkpoint (`last.pt`, which the next round plays from), and plays the run's eval opponents (the training opponents unless the run names others), `eval-games` games shared among them by weight; the best round's network is kept too (`best.pt`). The teacher plays the same games once: the copy's yardstick (`eval/teacher_win_rate` in TensorBoard, next to each round's `eval/win_rate`). A warm-up's verdict compares the last round's rate with the teacher's: it passes at 80% of it.

## An example: Whitechapel's cheater as the police's teacher

The **cheater** is a police bot that happens to know where Jack is. It wins almost every game, which makes it a strong teacher, and also one the student can't play exactly like, since the police network doesn't see Jack. That is the case where the extra rounds matter most:
- **In the cheater's own games, its pieces give the secret away.** Its officers stand where Jack is, so a student copying those games learns "stay in formation", which tells it nothing once it plays alone.
- **On the student's own positions, the labels teach what the student can use.** The student learns what the cheater would do given what the police see, averaged over where Jack may be: where Jack most likely is, learned from how real Jacks move rather than from a hand-written model.

What copying can't give the student is play that needs Jack's true position: when Jack could be in two places, the cheater always picks the right one, and the student can only spread its bets. The league's reinforcement learning, against real opponents, refines this afterwards. It is also why a copy of the cheater never reaches the cheater's own win rate: compare it with another player instead (the heuristic bot).

## Using it

In a run config, the side's `[<side>.imitate]` table:

| Key | Meaning |
|---|---|
| `teacher` | what the side's network copies |
| `patience` | the rounds stop once this many in a row (3 by default, at least 1) gain nothing beyond noise in their evaluations over the last that did |

How much a round records is the game's (`Game.warmUp`); the epochs' cap and the early stopping above are the trainer's. A league starts from the copy by naming its `last.pt` as the side's `base`. In a run config, `[<side>] start` starts the copy from a checkpoint instead of a new network.

The [training manual](training-manual.md), section 4, shows the common ways a side starts. `research/whitechapel/warm-up.toml` copies the cheater into new police networks this way. `fast4`'s police used `teacher = "cheater"`, in 4 rounds.

**Agreement is a diagnostic, not the goal.** It pools easy decisions with hard ones: a Whitechapel police search has about 4 choices, a move about 13. So an agreement figure says the copy is still learning, not how well it plays. The test is its win rate.

## In the code

All in `packages/train/src/thoth/train/imitation/`:
- `imitation_stage.py`: what one imitate run copies (teacher, opponents, how much, how many rounds); `imitation_task.py` makes it from the run's config.
- `recording_plan.py`: who plays and who labels a recording.
- `game_recorder.py`, `demonstrations.py`: playing and storing the labelled games, in worker processes.
- `student.py`: the network being trained.
- `imitate.py`: the imitate objective, the rounds from recording to a saved network; `imitation_run.py`: each round's network saved and evaluated, its teacher's rate on the same games.

## Reading

- Ross, Gordon & Bagnell (2011), *A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning* (DAgger).
- Chen et al. (2019), *Learning by Cheating*: a teacher with information the student lacks, copied with DAgger.
