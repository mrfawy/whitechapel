# Experiments

How a change to the learning is tried before a league is spent on it: change a config, run, compare. Why the learning works as it does is in [`rl-review.md`](rl-review.md); how to run a league is in the [training manual](training-manual.md).

## What an experiment is

An experiment is **a hypothesis as a few run configs that differ in one thing**: a shaper, a PPO setting, an opponent, a network. Each config is one training run, run with `make train`; the runs are compared on the same evaluations, and only a change that wins there goes into a league.

- **One run definition for every tool.** `make train`, the league and the network selection all hand the trainer the same thing: a run's config (`TrainConfig`, `packages/train/src/whitechapel/train/train_config.py`), filled with different values. An experiment's run is a league's run with its values written by hand.
- **One difference.** The configs of an experiment are the same file but for the key under test (and the run's label). Everything else (the start network, the opponents, the budget, the seed) stays put, so a difference in the results is the key's.
- **A baseline, run twice.** One config is the baseline, run on two seeds: the gap between those two runs, which differ in nothing but chance, is the noise. A candidate is better only by more than that gap.
- **Files:** `packages/train/config/experiments/<experiment>/<run>.toml`, each with a comment line saying the hypothesis it tests.

```
make train ARGS="--config packages/train/config/experiments/police-shapers/pursuit.toml"
```

`make train` reads `packages/train/config/train.toml` unless `--config` names another file; a flag typed after it wins over the file. A run takes the machine's memory as a league's run of the same side and workers does (the [training manual](training-manual.md), section 3).

## The run definition's keys

Each key is a flag of `make train` without its dashes (`make train ARGS=--help` lists them all with their defaults). The ones an experiment sets most:

| Key | Default | What it does |
|---|---|---|
| `game` | | the game, by the name it registers (`whitechapel`) |
| `side` | the game's first | the learner |
| `episode` | the game's shortest | `night` or `game` for Whitechapel |
| `init` | none | the checkpoint the run starts from (its network shape too); without it, a new network of the `[actor]` and `[critic]` tables' shape |
| `training-opponents` | `["random"]` | what it trains against, one drawn per game by weight: each `spec` or `spec:weight`, a bot's name or a checkpoint `.pt`; weights left out are even. `opponent = "x"` is short for one |
| `eval-opponents` | the training opponents | what its evaluations play, the same way: the same games for runs with the same seed, so runs are compared on the same evaluations |
| `decisions` | 300,000 | the budget, in the learner's decisions; 0 evaluates the start network only |
| `full-budget` | false | train the whole budget even once the run passes (an experiment compares whole runs) |
| `epoch` | 20,000 | decisions between evaluations: the points of the learning curve |
| `eval-episodes` | 100 | games per evaluation, shared among the eval opponents by weight (300 over 4 opponents: about 75 each, ±11 points on each one's rate, ±6 on the total) |
| `seed` | 0 | the run's seed: its training games and its evaluation games |
| `envs` | 7 | worker processes, for training and again for evaluation |
| `run-label` | none | the start of the run's name (`<label>-police-vs-...-<time>`): name the runs of an experiment by what they test, so two started in the same second never collide |
| `jack-shaper`, `police-shaper` | `home`, `pursuit` | each side's reward shaper, by name (rl-review section 4; `none`: no shaping) |
| `outcome`, `night-outcome`, `gamma-jack`, `gamma-police` | 1, 0.25, 0.99, 1 | the outcomes and the discounts |
| `learning-rate`, `gae-lambda`, `collect-steps`, `buffer`, `clip`, `entropy`, ... | PPO's defaults | PPO's settings (rl-review section 4) |

## Reading the results

Each run writes to TensorBoard (`make tensorboard` here, `make tunnel` for srv's) under `training/logs/tb/<run>/`, and its checkpoints to `training/checkpoints/<run>/`.

- **The learning curve per eval opponent:** `eval/<opponent>/win_rate`, one point per evaluation (a bot by its name, a checkpoint by the last parts of its path: `fast4-deploy-jack`). Filter TensorBoard's runs by the experiment's label to see its runs side by side.
- **The total:** `eval/win_rate`, every eval opponent's games together, the opponents drawn by weight. The run's pass mark and its best checkpoint go by it. `eval/random_win_rate` is a random learner's against the same opponents.
- **The end rates:** each curve's last point, the network the run ends with (`last.pt`, which a league would keep).
- **The noise:** the baseline's two seeds. Compare a candidate's end rates (and the shape of its curves) with both: better than the baseline only where it is above both of them by more than their gap. Against one opponent alone, an evaluation of 75 games is ±11 points, so a single opponent's curve says less than the total.
- **The training opponent and the others:** a run that gains against the opponent it trains against and loses against the others has learned that opponent, not the game.

## Adding a shaper

A shaper is one formula for one side's rewards (`packages/env/src/whitechapel/env/rl/shaping/`):

1. **Measure its movement first**, as [When a side stops learning](stalled-learning.md) did for the formation potentials: how well it predicts a night's outcome on recorded games, and how much it moves a decision. A formula that predicts nothing has nothing to teach.
2. **One class, its own file:** a `Shaper` subclass registered by side and name (`@SHAPERS.register(Side.police, "name")`), with
   - `formula(game)`: the unscaled potential, made of the terms in `terms.py` (Jack's distance home, the officers' distances to Jack and his way home, the belief at his spot and hideout, P_block, the interception); a new fact of the game is a new term there;
   - `scaleFactor()`: its size, a constant with the reason beside it. Match its movement to an existing shaper's: a formula that moves twice as much a decision gets half the scale.
3. **A test** that its potential is its scale factor times its formula (every registered shaper gets one: `packages/env/tests/rl/test_shaping.py`).
4. **An experiment:** its run next to the baseline's, `police-shaper = "<name>"` (or `jack-shaper`).

Its potential may read what the side can't see (Jack's true spot): a reward is never an input to the policy. Whatever the formula, a night's shaping adds up to zero (rl-review section 4), so a shaper only moves reward earlier: it can make the right moves easier to find, never change which play is best.

## The first experiment: police shapers

`packages/train/config/experiments/police-shapers/`: **does the formation shaper teach the police more than no shaping and more than today's `pursuit`?** The police from fast4's base (`training/leagues/fast4/base/police.pt`) train 300,000 decisions of whole games against fast4's Jack pick, evaluated every 50,000 decisions on 300 games against fast4's, fast3's and fast1's Jack picks and the evasive bot (even weights), with the police's PPO settings of fast4 (8,192 decisions an update, λ 0.99).

| Run | `police-shaper` | Hypothesis |
|---|---|---|
| `none` | `none` | the baseline: the outcomes alone |
| `none-seed1` | `none` | the baseline on seed 1: its gap to `none` is the noise |
| `pursuit` | `pursuit` | today's shaping, the one the leagues train with: a new shaper must do better than it, not only better than none |
| `formation` | `formation` | how well the whole formation is placed to block Jack's way home or arrest him teaches the police better than pursuit |

The formation shaper pulls as hard as `pursuit`, on average: its two terms are weighted 0.8 and 0.2 (P_block moves about 0.005 a police decision, P_arrest about 0.043, so arresting carries about two thirds of the pull), and its scale, 2.1, matches pursuit's movement (about 0.0132 a decision, against the formula's 0.0063; 100 games of fast4's generation 6 police against Jack's Nash mix). It moves less often (16% of police decisions, against pursuit's 43%), in larger steps: part of what the experiment tests.
