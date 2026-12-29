# Reading a league: the measurements, and what they point to

For whoever decides what to try next: rewards and shaping, network shapes, PPO's settings, the bases and their warm-ups, the league itself. A league runs for days, so a change should come from what the measurements say, not from a guess. This guide says what each measurement is, how it is made, how noisy it is, and which levers a pattern of readings points to. Its worked example is Whitechapel's league fast4.

## The toolbox

| Measurement | Command | What it answers | Made from |
|---|---|---|---|
| **Standings** | `make remote-status GAME=whitechapel` | Who rates highest against the other side's population (rating), whose worst case is best (the deployment pick) | the league's table: its runs' last evaluations and its own matches |
| **Summary and verdict** | `make remote-report GAME=whitechapel`, then `training/leagues/<name>/report/summary.txt` | Do the newest mains rate above the older ones? Do the main exploiters win less against the main than before? "Still learning" or "stalling", when the league stops | the league's table |
| **Progress plots** | the same, `report/*.png` | The same over generations: strength against the fixed pool, the mains' ratings between their pool and their benchmark, who beats whom | the league's table |
| **Training curves** | TensorBoard (`make tunnel`; [Reading a run in TensorBoard](tensorboard.md)) | Inside one run, update by update: returns, entropy, the critic's loss, the run's own evaluations | the run's log |
| **Run diagnostics** | `make remote-pull`, then `make league-diagnostics GAME=whitechapel ARGS="--name <league>"` | For every finished run: did it win more, did it move its policy, how does its last network play, does its critic know anything | each run's record of its evaluations, its TensorBoard log, and probes on its last evaluation's traced games |
| **Probes** | `make probe PROBE=<name> TRACE=<trace or folder>` ([telemetry](telemetry.md#probes)) | Any question over traced games, by hand: a run's evaluations as a curve, a fresh critic next to the run's (`critic --fresh`), how often a network plays a bot's move (`agreement`) | the traces, replayed |
| **Warm-up verdict** | the imitate run's log (`training/logs/train.log`) | Does the copy play as well as its teacher (or, for a teacher no network can match, as a fair player)? | the warm-up's evaluation games, the teacher on the same games |

The league's own measurements say **whether** a side improves. The run diagnostics say **why not**, when it doesn't: they are the ones to read before changing anything.

## For any game

Every measurement here is the trainer's, and the trainer knows no game: it works per side, for whatever sides a game declares, and the examples below are Whitechapel's only because it is the game we train. What a game supplies, all through `core`'s protocols, is what it already must to be trained: its environment (`TurnBasedEnv`, which writes the winner and each side's outcome reward), and `Game.actionKind`, which names each decision's kind in the game's words for the "per game" counts. The diagnostics' tests play the toy game (`toychase`), so they stay game-free.

## The run diagnostics

### How they are made

For each finished training run, `make league-diagnostics GAME=whitechapel` reads two things the run left behind:

- **Its record** (`train/diagnostics/training_curves.py`): its first and last evaluation's rate, by its own metric, from the record of its evaluations its checkpoint keeps; and, from its TensorBoard log, what only training writes there ([Reading a run in TensorBoard](tensorboard.md)): its policy's entropy, its critic's loss, its training games' returns, each its first quarter of updates against its last.
- **Its last evaluation's games** (`traces/eval-<decisions>` in its folder, traced with telemetry on, [telemetry](telemetry.md)): the games the network of that evaluation (`evaluations/<decisions>.pt`, for a PPO run the end of its training) played against the run's own eval opponents. Four probes replay them (doc/telemetry.md, "Probes"), each at the run's positions only, never playing a new game:
  - `moved`: at every one of the network's decisions, both it and its run's **start network** (the checkpoint it began from) are given the same observation, and each answers with its probability for every legal move. The start network is only asked.
  - `critic`: the network's critic values each of its positions, and each decision's return is what the side was paid from there to the end, with the run's own reward settings and gamma.
  - `rewards`: each game's rewards by their parts, paid as the run paid them.
  - `kinds`: each decision's kind, as the game names it (`Game.actionKind`).

Each probe's result is kept beside the trace (`traces/probes/<probe>/eval-<decisions>.json`), so a run is probed once; the table is `report/runs.txt`. It reads only saved files, so it can run on a copy of a league that is still training, on another machine. A run with telemetry off traced nothing: its line has no probes, and says why.

How many positions: the run's evaluation games (`train-eval`, 400 in fast5) times the side's decisions in a game (about 280 for the police, 30 for Jack).

### One line of the report

```
police  main  evaluations 60% -> 59% | entropy 0.70 -> 0.74 | critic loss 0.168 -> 0.138 | returns 1.39 -> 1.35
        | its last evaluation's games: moved 45% (KL 1.04), entropy 0.71; critic explains -2%;
        outcome +0.10, shaping +1.08; per game arrest 60.5, move 129.8, search 132.2
```
(the form, with fast4's generation 5 police main's readings)

| Field | What it is | How it is computed | Noise |
|---|---|---|---|
| **evaluations** a → b | the run's rate at its start and at its end against its eval opponents, by its own metric (a win rate, or a game's other metric) | the run's record of its evaluations (`train-eval` games each, the same seeds every time) | 100 games ±10, 400 games ±5; a change beyond ~14 (100) or ~7 (400) is real |
| **entropy** a → b | how undecided the policy is in training: the mean entropy of its move probabilities | TensorBoard (`update/ent_loss/mean`), the first quarter of its updates against the last | precise |
| **critic loss** a → b | the critic's error on its own training targets | TensorBoard (`update/vf_loss/mean`), the first quarter against the last | the targets are partly the critic's own guesses (unless λ is 1), so a low loss does **not** mean a good critic: read "critic explains" |
| **returns** a → b | the training games' mean return | TensorBoard (`training/returns_stat/mean`), the first quarter against the last | moves with the opponents a run is given, not only with how it plays |
| **moved** x% | how often the last network's likeliest move differs from the start network's | `moved`: over every position of its last evaluation, the share where the two networks' top moves differ | precise: thousands of positions |
| **KL** | how far the last network's move probabilities moved from the start's, flips or not | `moved`: per position, Σ p_end · ln(p_end / p_start) over the legal moves (each network's probabilities over the legal moves, a floor of 1e-12), averaged over the positions | precise |
| **entropy** (its games) | how undecided the last network plays its evaluation games | `moved`: its mean entropy over the legal moves at its positions | precise |
| **critic explains** | how much of the returns the critic predicts from a position | `critic`: 1 − Var(return − value) / Var(return) over its positions | rough with few games (±15 or so at 20): read the pattern over runs, not one value |
| **outcome** | the side's mean outcome reward a game | `rewards`, with the run's reward settings | as the evaluations |
| **shaping** | the side's mean shaping a game, with the run's reward settings | `rewards` | a game's shaping adds up to zero by design (the tests hold it), so it is near 0; how much it moved the rewards on the way is `rewards`' `shapingMoved` (`make probe PROBE=rewards`) |
| **per game** | the side's decisions of each kind a game | `kinds`: the game names each action's kind (`Game.actionKind`) | moderate: differences of 2× and more are real |
| **not probed** | why a probe didn't answer: no evaluation on record, no trace (telemetry off), no start network | | |

### What the numbers mean, with scales

**moved and KL.** One position, three legal moves for officer 2:

```
start network:  crossing 117: 40%   118: 35%   96: 25%     likeliest 117
end network:    crossing 117: 20%   118: 55%   96: 25%     likeliest 118   → changed
KL = 0.20·ln(0.20/0.40) + 0.55·ln(0.55/0.35) + 0.25·ln(0.25/0.25) = 0.11
```

| KL averaged over positions | What a run did to its policy |
|---|---|
| under ~0.02 | barely moved it |
| ~0.05–0.1 | shifted its preferences |
| ~0.5–1 and more | made it prefer a different move in many positions |

**critic explains.** Four positions, two won and two lost games:

```
return:          +1    +1    −1    −1
a useful critic: +0.8  +0.6  −0.7  −0.9   → explains ~93%: it knows from the position how the game will go
fast4's critic:  +0.1  +0.2  +0.1  +0.2   → explains ~0%: it can hardly tell a won game from a lost one
```

PPO judges each move by how much better things went than the critic expected. A critic that explains ~0% leaves that judgement to luck: a good move in a lost game is punished, a bad one in a won game rewarded, and only many games per update average the luck away.

## From readings to levers

Read the patterns over several runs and both sides; one run proves little. The commonest patterns, and where each points:

| Pattern | Likely meaning | Levers to consider |
|---|---|---|
| **evaluations rise; moved moderate** | the run learns | none: let the league run; compare generations in the summary |
| **evaluations flat; moved large (KL ~0.5+)** | the updates move the policy, but not towards winning: mostly noise the policy follows | more games per update (`collect-steps`), a lower learning rate (`[<side>.ppo]`), budgets to keep enough updates; then why the signal is noisy (next rows) |
| **evaluations flat; moved tiny (KL < ~0.02)** | the updates barely move the policy | a higher learning rate, more passes per update, a larger entropy weight |
| **entropy falling towards 0** | the policy settles into one habit | a larger entropy weight; diverse opponents (the league's pools) |
| **critic explains ~0** | the critic can't take the luck out of the judgement | first, is a position predictable at all? Train a fresh critic on the run's traced games (`make probe PROBE=critic TRACE=<trace> ARGS=--fresh`: half the games to learn from, the other half to judge both on): if it explains much more, the critic's training is the problem (λ, critic passes); if not, the game's outcome is hard to read from a position: more games per update, outcome-related rewards on the way, an auxiliary prediction of the hidden state |
| **event rewards large next to the outcome** | the events, not the game's result, drive learning | lower their weights (the reward settings already refuse any that could outweigh a lost game) |
| **per-game habits drift, evaluations flat** | the policy explores strategies none of which wins more against these opponents | often fine; check the habit against the other side's strongest players in the standings |
| **exploiters gain, mains don't** | learning works from a weaker start; the mains are at a ceiling for their inputs and signal | the information the network gets (observations, auxiliary predictions), the network's shape |
| **a side's mains rate level for generations, the other side improves** | possibly the other side's gains (ratings are relative) | read both sides' standings and `payoff.png` before concluding |

### The worked example: fast4

| Readings | Decision |
|---|---|
| generations 2–4: police mains' evaluations flat, moved ~45% (KL ~1.0), entropy flat, critic explains −15% to 27% | not "stopped moving", not a collapse: noisy updates |
| a fresh critic trained on 240 games explains ~10% at best, a bigger one no more; the main's own explains −1% | a position says little about the outcome; the main's critic trained badly (λ 0.99): λ 1 |
| shaping +0.48 a game, the same in won and lost games | the shaping wasn't the problem; per-night outcomes and per-night shaping, a design decision for the signal on the way |
| still flat after those, moved ~45% | more games per update (about 110) and a learning rate of 1e-4 |
| the first run on those: KL 0.06, moved 16%, evaluations +5 | the policy now shifts gently; the generation 6 main decides |

## Caveats

- **The probes measure the network of the run's last evaluation**, on its own positions in those games: for a PPO run, the network that came out of it.
- **Its opponents are the run's own eval opponents** (its training opponents unless it names others): a main exploiter's evaluation is against the main it trains against.
- **Outcome and shaping are paid with the run's own reward settings** (its checkpoint's record), as its training was.
- **Few evaluation games** make "critic explains" rough; everything per position is precise. Read patterns across runs.
- **The training curves' entropy, critic loss and returns** are TensorBoard's, which only training writes; a run that trained nothing (a budget of 0) has none.
