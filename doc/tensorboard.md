# Reading a run in TensorBoard

What each section of a training run's TensorBoard means, which charts to look at first, and which to leave alone. Every PPO run writes the same tags (one TensorBoard run per training run, named after it); a league adds its own (`league/...`, the [training manual](training-manual.md), section 6). How runs, studies and the league fit together is in [Architecture](architecture.md).

On the training machine: `http://srv:6006`; here: `make tensorboard`. Filter runs by name (a comparison's runs share the start of their labels, `police-shapers-...`).

## The sections

| Section | Written by | What it is |
|---|---|---|
| **eval** | the run's evaluations (ours) | **the measure of progress**: the learner's win rate on the evaluation games, at the start and every `eval-every` decisions |
| **training** | Tianshou, on the games the learner trains on | the training games of each round (8,192 decisions): their length and returns |
| **update** | Tianshou's PPO, once per round | the learning step: its losses and the policy's entropy |
| **info** | Tianshou | counters and timings (how many games, decisions and updates so far; seconds spent where) |
| **text** | the run (ours) | `config`: the run's whole config; `stopped`: why it ended |

Tags ending in `/mean`, `/std`, `/min`, `/max` are those statistics over one round. `smoothed_loss/...` is a running average of the losses, for a calmer curve; read the `/mean` ones.

The evaluation games are matches (`train/evaluation_matches.py`), not Tianshou's: Tianshou only trains, and writes no `test/...` charts. What the evaluation games looked like (their length, who won each) is in their traces: `make traces TRACE=<run folder>/traces/eval-<decisions>` lists them, a line per game.

TensorBoard holds what a run measures while it trains. What is asked of its games afterwards (how far its policy moved, how much its critic explains, its decisions of each kind) comes from their traces instead ([telemetry](telemetry.md)): a league's run diagnostics read three of the charts below from here (`update/ent_loss/mean`, `update/vf_loss/mean`, `training/returns_stat/mean`, early against late) and the rest from probes on the run's last evaluation's games ([Reading a league](diagnostics.md)).

## Look at these first

| Chart | What it is | Healthy | Warning |
|---|---|---|---|
| **`eval/win_rate`** | the learner's win rate over all evaluation games (with 300 games, about ±6 points by chance) | rises over evaluations, above `eval/random_win_rate` (a random player on the same games) | flat within the noise for several evaluations: the run stops itself there (patience) |
| **`eval/<opponent>/win_rate`** | the same against each evaluation opponent (each gets its share of the games: 75 of 300 for four, so about ±11 points) | rises against the training opponent, and against the others too | rises only against a weak bot: it learned to beat that bot, not to play |
| **`update/ent_loss/mean`** | the policy's entropy (Tianshou's name for it): how undecided its moves are, averaged over positions | falls slowly: the policy becomes more decided as it learns | falls fast towards 0: it stopped exploring; stays flat: it isn't learning anything |
| **`update/vf_loss/mean`** | the critic's error: how far its estimate of a position's return is from the return | falls, then holds low | rises steadily: the critic can't follow the returns |
| **`training/returns_stat/mean`** | the learner's average return per training game (outcome plus shaping) | rises with the win rate | it rises while `eval/win_rate` doesn't: the learner found something the reward pays for that doesn't win (shaping exploited) |
| **`training/lens_stat/mean`** | how many of the learner's decisions a training game lasts | changes as play changes (the police catching Jack sooner shortens games) | a sudden jump: something about play changed; check the win rates beside it |

## Leave these alone

| Chart | Why |
|---|---|
| `update/actor_loss/mean` | PPO's clipped objective for the policy. It is near 0 and slightly negative by construction in every round, whether the policy improves or not; its value says nothing about progress |
| `update/loss/mean` | the sum PPO minimises (the actor's loss, plus the critic's, minus a bonus for entropy). It mixes three things on different scales; read `vf_loss` and `ent_loss` apart instead |
| `training/pred_dist_std_array_stat/...` | a statistic Tianshou records of the action distribution's raw numbers; not a measure we use |
| `info/best_reward`, `info/best_reward_std`, `info/best_score`, `info/test_step`, `info/test_episode`, `info/timing/test_time` | always 0: Tianshou's own evaluation step is off (the run gives it no test collector and drives its epochs itself). The run's evaluations are ours, `eval/...`, and its best network `best.pt` |

## Useful when something looks wrong

| Chart | What it tells |
|---|---|
| `info/timing/train_time_update` against `info/timing/total_time` | how much of the run's time went to learning (the rest is playing games: the training's and the evaluations'); on a CPU most of it is learning |
| `training/collect_time` | seconds a round's training games took to play; an evaluation's time is in the console's line for it (the seconds since the run's evaluations began) |
| `update/gradient_steps` | gradient steps per round (collect-steps × repetitions ÷ batch size; 128 for 8,192 decisions, 4 passes, batches of 256) |
| `training/n_collected_episodes` | how many training games a round held (about 20 police games in 8,192 decisions): how many outcomes each update learns from |
| `update/auxiliary/<target>/loss`, `update/auxiliary/<target>/one_of_n`, `update/auxiliary/kl` | only for a network with auxiliary heads ([Auxiliary heads](auxiliary-heads.md)): the head's error, how many spots its guess narrows Jack down to, and how far its step moves the policy |

## An example: police-shapers-1's baseline candidate (no shaping)

The police from fast4's base against fast4's Jack, evaluated on 300 games against four Jacks:

| Decisions (the update columns: that round's) | `eval/win_rate` | evasive | fast1's Jack | fast3's Jack | fast4's Jack | `update/ent_loss/mean` | `update/vf_loss/mean` |
|---|---|---|---|---|---|---|---|
| 0 | 40% | 61% | 37% | 28% | 38% | — | — |
| 49,158 (round 6) | 51% | 64% | 53% | 50% | 40% | 0.89 | 0.052 |
| 98,316 (round 12) | 49% | 70% | 58% | 42% | 28% | 0.78 | 0.034 |
| 147,474 (round 18) | 61% | 75% | 63% | 53% | 52% | 0.71 | 0.044 |
| 196,632 (round 24) | 66% | 83% | 66% | 62% | 52% | 0.62 | 0.030 |
| 245,790 (round 30) | 64% | 87% | 70% | 53% | 48% | 0.58 | 0.039 |

The run is learning: the total rises well beyond its noise (40% to 64-66%), against every opponent, the entropy falls steadily (0.92 in the first round to 0.58: the police become more decided) and the critic's error stays low. The gain against fast4's Jack, the one it trains against (38% to about 50%), is the smallest: the other Jacks are easier to beat with what it learns.
