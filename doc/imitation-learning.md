# Imitation learning

Before a league starts, each population (the players trained and rated together: Whitechapel's Jack and police, `player.jack` and `player.police`) needs a **base network**: the network every learner of that population starts from. A network with random weights almost never wins against decent opponents, so it gets no outcome to learn from. The warm-up solves this by **imitation**: a new network first learns to play like a **teacher**, and reinforcement learning (the league) then improves on it. AlphaStar starts its agents the same way.

Everything here is generic: the trainer knows no game. The teacher is any policy a game registers (a scripted bot) or a checkpoint (an earlier league's network).

## The words

- **Teacher:** whatever the student imitates, any policy: a scripted bot, an earlier network, or a bot that plays with information the student doesn't have. A league config names it by its registered name (`evasive`, `cheater`, `oracle`, ...) or by a checkpoint.
- **Student:** the new network.
- **Opponents:** the pool of the population's opponents (the other population's pool, or its own in a symmetric game), played in turn.
- **Label:** the teacher's choice at a position, what the student learns to predict.

## One round: copying the teacher's games

The teacher plays whole games against the opponents. At each of its decisions we record what it saw and what it did. A symmetric game's population plays both seats, so its teacher is recorded from both, in turn, game by game. The student then learns, by supervised learning, to pick the teacher's action from what it sees (the actor), and to predict how the game went from there (the critic). This is **behavioural cloning**.

Its weakness is that the student only ever trains on positions the *teacher* reached. Once it plays itself, a small mistake leads to positions it never saw, and in long games those mistakes add up. The more the student's play differs from the teacher's, the sooner that happens.

## More rounds: DAgger

DAgger (Ross, Gordon & Bagnell, 2011) fixes which positions the student learns from:

1. Round 1 is behavioural cloning, as above.
2. In each later round the **student plays** its own games, and at each of its decisions the **teacher says what it would do**. That answer is the label; the student's own move is the one played.
3. Each round's recording is added to the earlier ones, and the student trains on all of it.

The student so learns on the positions it actually reaches. The critic learns from the student's own games, so it judges positions by how the student plays, not the teacher. Behavioural cloning is just DAgger with one round, so DAgger is the general method, not a special case for one game or one kind of teacher. Extra rounds pay off most when the games are long, or when the student can't play exactly like the teacher.

**How many rounds, and how many epochs a round:** both are caps, and training stops sooner once it stops improving. This is *early stopping*: it watches how the student does on decisions it didn't train on, held out from the newest games.
- **Epochs:** a round stops after 2 epochs in a row that improve neither the agreement with the teacher nor the critic's error beyond noise.
- **Rounds:** from round 3 on, the rounds stop at the first one whose agreement on the student's own positions isn't above the round before's beyond noise. Round 2 is the first measured on the student's own positions, so round 3 is the first that can be compared.
- **Noise** is the trainer's one rule, two standard errors.

The cost: each extra round plays as many games again, and trains on everything recorded so far, so later rounds take longer.

## Rounds saved, one at a time

Each round ends by saving what the next one needs, in a folder beside the warm-up's result (`training/curricula/<curriculum>/<population>-rounds/`): the student after the round (`student.pt`), every decision recorded so far as the round split them (`training.npz`, and the held-out decisions in `holdout.npz`), and the round's record (`rounds.json`: its epochs, its decisions, its agreement with the teacher). The next round starts from that folder, so it can run in another process, after someone has looked at the round.

- **The whole warm-up** (`make warmup`, or the league's warm-up) is the rounds in a loop, stopped by the rule above. A warm-up interrupted goes on from its last finished round.
- **One round at a time** (the league command's `--warm-up-round`) runs the next round and stops; `--warm-up-finish` then makes the network from the last finished round. That is how the research loop runs a warm-up: its crew judges each round and decides whether another is worth its hours ([training manual](training-manual.md), section 9).
- **The student carries over:** each round continues the last round's network, with a fresh optimizer, since a round may run in a process of its own.
- **Finishing** saves the last round's network as the warm-up's result (`<population>.pt`), measures it against the opponents next to the teacher, writes its verdict (`<population>.txt`) and removes the rounds' folder.

## An example: Whitechapel's cheater as the police's teacher

The **cheater** is a police bot that happens to know where Jack is. It wins almost every game, which makes it a strong teacher, and also one the student can't play exactly like, since the police network doesn't see Jack. That is the case where the extra rounds matter most:
- **In the cheater's own games, its pieces give the secret away.** Its officers stand where Jack is, so a student copying those games learns "stay in formation", which tells it nothing once it plays alone.
- **On the student's own positions, the labels teach what the student can use.** The student learns what the cheater would do given what the police see, averaged over where Jack may be: where Jack most likely is, learned from how real Jacks move rather than from a hand-written model.

What copying can't give the student is play that needs Jack's true position: when Jack could be in two places, the cheater always picks the right one, and the student can only spread its bets. The league's reinforcement learning, against real opponents, refines this afterwards. It is also why a copy of the cheater never reaches the cheater's own win rate: compare it with another player instead (the heuristic bot).

## Using it

In a league config (`packages/train/config/league.toml`), in each population's table (`[player.jack]`, `[player.police]`; a symmetric game's `[player]`):

| Key | Meaning |
|---|---|
| `teacher` | what the population's warm-up copies |
| `teacher-max-rounds` | the most rounds: 1 (default) copies the teacher's games; more allows DAgger rounds on the student's own games, which stop sooner once a round gains nothing |
| `pool` (its opponents') | the opponents the warm-up plays |
| `base` | skip the warm-up and start from this checkpoint as it is |

The [training manual](training-manual.md), section 4, shows the common ways a population starts. `fast4`'s police use `teacher = "cheater"` with `teacher-max-rounds = 4`.

**Agreement is a diagnostic, not the goal.** It pools easy decisions with hard ones: a Whitechapel police search has about 4 choices, a move about 13. So an agreement figure says the copy is still learning, not how well it plays. The test is its win rate.

## In the code

All in `packages/train/src/whitechapel/train/imitation/`:
- `imitation_stage.py`: what one warm-up copies (teacher, opponents, how much, how many rounds).
- `recording_plan.py`: who plays and who labels a recording.
- `game_recorder.py`, `demonstrations.py`: playing and storing the labelled games, in worker processes.
- `student.py`: the network being trained.
- `imitate.py`: the rounds, from recording to a saved network and its verdict: `runRound` (one round), `finish` (the network from the last round), `run` (the whole warm-up).
- `warm_up_rounds.py`, `round_record.py`: what the finished rounds leave for the next, and each round's record.

## Reading

- Ross, Gordon & Bagnell (2011), *A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning* (DAgger).
- Chen et al. (2019), *Learning by Cheating*: a teacher with information the student lacks, copied with DAgger.
