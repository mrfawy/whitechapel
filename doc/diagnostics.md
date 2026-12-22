# Reading a league: the measurements, and what they point to

For whoever decides what to try next: rewards and shaping, network shapes, PPO's settings, the warm-up, the league itself. A league runs for days, so a change should come from what the measurements say, not from a guess. This guide says what each measurement is, how it is made, how noisy it is, and which levers a pattern of readings points to. Its worked example is fast4 (`doc/stalled-learning.md` keeps the full story).

## The toolbox

| Measurement | Command | What it answers | Made from |
|---|---|---|---|
| **Standings** | `make remote-status` | Who is strongest against their opponents' best mix (rating), who that mix uses (weight), whose worst case is best (the deployment pick) | the league's matches |
| **Summary and verdict** | `make remote-report`, then `training/leagues/<name>/report/summary.txt` | Are the mains improving against a fixed pool? Are the newest players better than the older ones? "Still learning" or "stalling" | the league's matches |
| **Progress plots** | the same, `report/*.png` | The same over generations: strength against the fixed pool, the main between its pool and its benchmark, who holds the mixes, who beats whom | the league's matches |
| **Verdicts** | the league's log; the run diagnostics (each run's); the research loop's evaluator (each generation's) | Did each population's new main beat the best earlier main on the fixed pool? Did each run's training help (its end network against its start)? | games played for each, the two players on the same games, until the signal is clear (the paired rule, "The match probe") |
| **Training curves** | TensorBoard (`make tunnel`) | Inside one run, update by update: returns, entropy, the critic's loss | the run's log |
| **Run diagnostics** | `make remote-pull`, then `make league-diagnostics ARGS="--name <league>"` | For every judged run: did it win more (its verdict), did it move its policy, how does its end network play, does its critic know anything | each run's verdict, and its start and end networks, replayed |
| **Warm-up verdict** | `training/curricula/<curriculum>/<population>.txt` | Does the copy play as well as its teacher (or, for a teacher no network can match, as a fair player)? | the warm-up's evaluation games |
| **The probes** | `python -m whitechapel.train.diagnostics.<probe>` (below, "The probes") | Targeted questions: can a position predict the outcome, does a change help, what did a network learn or forget, what does each reward pay | games played for the question |

The league's own measurements say **whether** a population improves. The run diagnostics say **why not**, when it doesn't, and the probes test a suspicion before anything changes: they are the ones to read before changing anything. The research loop's crew reads this guide when it needs to know why ([the research loop, simply](research-loop.md)), and so should anyone deciding by hand. Where each measurement is made in a generation, and what it decides, is in [The league, step by step](league-step-by-step.md).

## For any game

Every measurement here is the trainer's, and the trainer knows no game: it works per population, the players trained and rated together (one per side in an asymmetric game such as Whitechapel, `player.jack` and `player.police`; one for both seats in a symmetric game, `player`), and the examples below are Whitechapel's only because it is the game we train. What a game supplies, all through `core`'s protocols, is what it already must to be trained: its environment (`TurnBasedEnv`, which writes the winner, none for a draw, and each seat's outcome reward), and `Game.actionKind`, which names each decision's kind in the game's words for the "per game" counts. A draw counts as half a win in every win rate. The diagnostics' tests play the toy game (`whitechapel.toy`), so they stay game-free.

## The run diagnostics

### How they are made

For each judged training run, the league's records give its **start network** (the checkpoint it began from), its **end network** (the checkpoint it finished with), its **opponents** (the mix it trained against) and its **verdict**: once the run has trained, the league plays both networks against the run's opponents on the same games, each opponent its share of the run's games, by the paired rule ("The match probe", below), until their difference is clear (better or worse), or the noise is within 5 points (level), or 400 games each (level). The diagnosis then plays **20 games**:

- **Only the end network plays**, sampling its moves as in training, from each seat its population plays in turn, against opponents drawn from the run's own opponents by their shares.
- **At every one of its decisions**, both networks are given the same observation, what its seat sees there, and each answers with its probability for every legal move. The start network is only asked; its answer is never played.
- **The end network's critic** is asked too: its value of the position.
- **After each game**, every decision's return is known: everything the network was paid from that decision to the end, the outcome included.

A police run gives about 5,600 decisions (20 games of ~280), a Jack run about 600. Each run's diagnosis is kept beside its checkpoints (`diagnosis.json`), so a run is diagnosed once; the table is `report/runs.txt`. It reads only saved files, so it can run on a copy of a league that is still training, on another machine.

### One line of the report

```
player.police main  verdict 60% -> 59% (± 7%, level) | moved 45% (KL 1.04) | entropy 0.70 -> 0.74 | critic loss 0.168 -> 0.138
        | returns 1.39 -> 1.35 | its games: won 55%, outcome +0.10, shaping +1.08, critic explains -2%;
        per game arrest 60.5, move 129.8, search 132.2
```
(fast4's generation 5 police main)

| Field | What it is | How it is computed | Noise |
|---|---|---|---|
| **verdict** a → b (± n, result) | the start network's win rate against the run's opponents, and the end network's on the same games; the noise of their difference and the result | the league's verdict on the run (above): 40 games each at a time, until the difference is beyond the noise (better, worse) or the noise is within 5 points (level), at most 400 each (level) | printed: two standard errors of the difference, counted opponent by opponent (the same seeds make the true noise smaller still); a better or worse is real |
| **moved** x% | how often the end network's likeliest move differs from the start network's | over every recorded position: the share where the two networks' top moves differ | precise: thousands of positions |
| **KL** | how far the end network's move probabilities moved from the start's, flips or not | per position, Σ p_end · ln(p_end / p_start) over the legal moves (each network's probabilities over the legal moves, a floor of 1e-12), averaged over the positions | precise |
| **entropy** a → b | how undecided the policy is: the mean entropy of its move probabilities | from the run's log, the first quarter of its updates against the last | precise |
| **critic loss** a → b | the critic's error on its own training targets | from the run's log, the first quarter against the last | the targets are partly the critic's own guesses (unless λ is 1), so a low loss does **not** mean a good critic: read "critic explains" |
| **returns** a → b | the training games' mean return | from the run's log, the first quarter against the last | moves with the opponents a run is given, not only with how it plays |
| **won** | the end network's share of the 20 diagnosis games won | | ±22: a sanity check, not a measure; use the **verdict** |
| **outcome** | the mean outcome reward a game | | as **won** |
| **shaping** | everything else a game paid: the shaping and the game's event rewards (Whitechapel's night outcomes) | a game's total reward minus its outcome | computed with the game's **current** reward settings, also for runs trained on older ones |
| **critic explains** | how much of the returns the critic predicts from a position | 1 − Var(return − value) / Var(return) over the recorded decisions | rough at 20 games (±15 or so): read the pattern over runs, not one value |
| **per game** | the end network's decisions of each kind a game | the game names each action's kind (`Game.actionKind`) | moderate: differences of 2× and more are real |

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

## The probes

Five tools, each answering one question a stalled or puzzling league raises. Each is a command (`uv run --all-packages python -m whitechapel.train.diagnostics.<probe> --help` lists its options); the four that play a network take `--game`, `--population`, `--network` (a checkpoint), `--opponents` (bot names or checkpoints, with `--weights`), `--games`, `--workers` and `--seed`, and play the population's seats in turn (both, in a symmetric game). Each is deterministic for its seed.

| Probe | The question | Use it when | Read it |
|---|---|---|---|
| **Run diagnostics** (`make league-diagnostics`, above) | is learning happening, or is it noise? | every generation | "From readings to levers", below |
| **Critic probe** (`critic_probe`) | can the outcome be read from a position at all, or is our critic the limit? | the critic explains little of the returns | below |
| **Match probe** (`match_probe`) | does change X help? | before betting a generation on a change that can be tried on networks that exist | below |
| **Agreement probe** (`agreement_probe`) | what did a network learn or forget, against a reference player? | play drifts; a teacher's lesson may be lost | below |
| **Reward breakdown** (`reward_breakdown`) | what does each reward term pay, in won and lost games? | before and after a reward change; shaping may pay for the wrong thing | below |

### The critic probe

**How it is made.** The network plays `--games` games (100 by default); at each of its decisions the probe keeps what it saw and the return that followed, three ways: **everything** (every reward to the end, discounted as in training), **outcome** (+1 won, −1 lost, 0 drawn), and **stretch** (every reward to the end of the stretch of play, where the game restarts its shaping: Whitechapel's night). The last fifth of the games is held out. A **fresh** critic of the network's shape trains on the rest for `--epochs` epochs (8 by default) per return, and each critic, the fresh one and the network's **own**, is scored on the held-out decisions: the share of the returns it explains, 1 − Var(return − value) / Var(return).

```
player.runner: can a position predict how the game goes? 200 games, the last 40 in which it decided held out (493 decisions to train on, 134 held out); a fresh critic of the network's shape trains 60 epochs per target
  everything  fresh    1%  own    1%
  outcome     fresh    1%  own    1%
  stretch     fresh    1%  own    1%
```

**Reading it.**
- **fresh well above own:** a position does tell how the game goes, and the network's critic hasn't learned it: its training is the limit (λ, the critic's passes or width).
- **both low:** a position says little, whatever the critic: the signal is the limit. More games per update, rewards on the way to the outcome (per stretch, if stretch explains more than outcome), an auxiliary prediction of what the network can't see.
- **stretch well above outcome:** the game is easier to judge a stretch at a time: rewards per stretch help the credit.
- Its noise grows as the held-out decisions shrink: a few hundred held-out decisions put a share within about ±10 points.

### The match probe

**How it is made.** Two players of a population (`--candidate`, `--incumbent`) play the same games against the same `--opponents` (each with its share of the games, `--weights`; evenly without): the same opponents, seats and seeds. A batch at a time (`--batch`, 40 games each), given out by the opponents' shares, it compares their win rates and stops once the signal is clear: the difference beyond two standard errors (**better** or **worse**), or the noise below `--margin` (5 points) with no difference beyond it (**level**), or at the cap `--max-pairs` (400 games each: **level**, no difference worth finding). The noise is counted opponent by opponent and seat by seat: each cell's own interval (Wilson's, so a batch of all wins or all losses never reads as certain), weighted by its share of the games. A pool mixes opponents a player nearly always beats with ones it rarely beats; pooled into one rate, that difference between opponents would count as noise. The same seeds make the true noise smaller still, which this doesn't count. At 400 games each it tells apart about 5 to 7 points.

It is the paired rule, and the league plays its own verdicts by the same code (`train/matches/`): each generation's, per population its new main against the best earlier main on the fixed pool (the research loop's evaluator reads it), and each run's, its end network against its start network on its opponents. Beside it, the precision rule measures one player's rate until its noise is small enough: the league's table, its benchmarks and the main exploiters' probes play by it. No evaluation in the league has a fixed number of games.

```
better: 90.0% against 30.0% (± 17.0%) over 40 games each; stopped: the signal was clear
```

**Reading it.** **better** or **worse** is a difference beyond the noise. **level** "within the margin" means any difference is smaller than the margin; **level** "at the cap" means the test couldn't tell within its games: a difference, if any, smaller than the noise it reached. Use it to test a change on networks that exist (the same network with a new reward, against its own run without it; two network shapes from the same warm-up) before a generation is spent on it.

### The agreement probe

**How it is made.** The network plays its own games (sampling, as in training); at each of its decisions the `--reference` player (a teacher, a scripted bot or another checkpoint, asked for its likeliest move) is asked what it would do, and the probe counts how often the network's likeliest move is the reference's, by the kind of decision (`Game.actionKind`).

```
player.chaser: how often its likeliest move is greedy's, on its own positions (20 games), by the kind of greedy's move (± two standard errors):
  move       39 decisions (1.9 a game)  agreed 36% ± 15%
  all        39 decisions (1.9 a game)  agreed 36% ± 15%
```

**Reading it.** Agreement is a diagnostic, not a goal: a network can win more and agree less. Compare a network with its start (did a run forget what the warm-up taught?), or one kind of decision with another (Whitechapel's police: moves against searches and arrests). A reference that breaks ties at random never agrees 100%, even with itself.

### The reward breakdown

**How it is made.** The network plays `--games` games (40 by default); each game's rewards to the population are added up by term: the **outcome**, the game's **events** (Whitechapel's nights), and each **shaper** by name (the game names its potential's parts: Whitechapel's `jackDistance`, `policeDistance`, `policeRoute`, `policeLocation`, `policeHideout`), each recomputed as the environment pays it. Games are grouped by how they ended.

```
player: what each reward term paid a game, by how the game ended (40 games); the shaping terms add up to the shaping paid (largest gap 0.0e+00)
         games  outcome   events  shaping    total
  won      35%   +1.000   +0.000   +0.000   +1.000
  drawn     0%
  lost     65%   -1.000   +0.000   +0.000   -1.000
```

**Reading it.** A lost game must still total negative (the shaping rules make sure; the report checks its terms add up to what was paid). A shaper that pays as much in lost games as in won ones guides nothing; one that pays more in lost games pays for the wrong thing. A term much larger than the outcome drives the learning more than the result does.

### Custom probes

When none of these answers a question, the research loop's crew writes its own: a script in the study's probes folder (`training/research/<study>/probes/`, outside git, so the loop's reset of the research branch never loses it), run, and reported with its decision (its name, its file, the question it answers and what it found). The study records it (the consultant's `probes` query lists them) and the unit's note shows it, so the framework can take in the probes that keep proving useful and this set grows from what was needed.

## From readings to levers

Read the patterns over several runs and every population; one run proves little. The commonest patterns, and where each points:

| Pattern | Likely meaning | Levers to consider |
|---|---|---|
| **verdicts better; moved moderate** | the run learns | none: let the league run; compare generations in the summary |
| **verdicts level; moved large (KL ~0.5+)** | the updates move the policy, but not towards winning: mostly noise the policy follows | more games per update (`collect-steps`), a lower learning rate (`[<population>.ppo]`), budgets to keep enough updates; then why the signal is noisy (next rows) |
| **verdicts level; moved tiny (KL < ~0.02)** | the updates barely move the policy | a higher learning rate, more passes per update, a larger entropy weight |
| **entropy falling towards 0** | the policy settles into one habit | a larger entropy weight; diverse opponents (the league's pools) |
| **critic explains ~0** | the critic can't take the luck out of the judgement | first, is a position predictable at all? The critic probe: if a fresh critic explains much more, the critic's training is the problem (λ, critic passes); if not, the game's outcome is hard to read from a position: more games per update, outcome-related rewards on the way, an auxiliary prediction of the hidden state |
| **shaping large and varying with play** | the shaping, not the outcome, drives learning | the reward breakdown, by shaper and in won and lost games; then lower its weights, or potentials that are 0 where a stretch of play ends (per night) |
| **a change looks promising** | it may help, or it may be noise | the match probe on networks that exist, before a generation is spent on it |
| **play drifts from what the warm-up taught** | a run may have forgotten a teacher's lesson | the agreement probe against the teacher, the start network against the end |
| **per-game habits drift, verdicts level** | the policy explores strategies none of which wins more against these opponents | often fine; check the habit against its opponents' mixes in the standings |
| **exploiters gain, mains don't** | learning works from a weaker start; the mains are at a ceiling for their inputs and signal | the information the network gets (observations, auxiliary predictions), the network's shape |
| **a population's mains rate level for generations, its opponents improve** | possibly its opponents' gains (ratings are relative) | read both populations' standings and `payoff.png` before concluding |

### The worked example: fast4

| Readings | Decision |
|---|---|
| generations 2–4: police mains' runs ended where they started, moved ~45% (KL ~1.0), entropy flat, critic explains −15% to 27% | not "stopped moving", not a collapse: noisy updates |
| a fresh critic trained offline on 240 games explains ~10% at best, a bigger one no more; the main's own explains −1% | a position says little about the outcome; the main's critic trained badly (λ 0.99): λ 1 |
| shaping +0.48 a game, the same in won and lost games | the shaping wasn't the problem; per-night outcomes and per-night shaping, a design decision for the signal on the way |
| still flat after those, moved ~45% | more games per update (about 110) and a learning rate of 1e-4 |
| the first run on those: KL 0.06, moved 16%, its end 5 points above its start | the policy now shifts gently; the generation 6 main decides |

## Caveats

- **The diagnosis plays the end network only**, on its own positions: it measures the network that came out of the run.
- **The shaping column uses the game's current reward settings.** For runs trained on older settings it says what they would be paid now.
- **20 games** make "won" and "critic explains" rough; everything per position is precise. Read patterns across runs.
