# Experiments

How a change to the learning is tried before a league is spent on it: change a config, run, compare. Experiments are the search side of the training cycle: short, fixed-budget runs over hypotheses, before the long league training, and again when a league stalls ([training manual](training-manual.md), "How the training is organised", has the cycle and the layers). Why the learning works as it does is in [`rl-review.md`](rl-review.md); how to run a league is in the [training manual](training-manual.md).

## What an experiment is

An experiment is **a hypothesis as a few run configs that differ in one thing**: a shaper, a PPO setting, an opponent, a network. Each config is one training run, run with `make train`; the runs are compared on the same evaluations, and only a change that wins there goes into a league.

- **One run definition for every tool.** `make train`, the league's runs, its warm-up and the network selection all hand the trainer the same thing: a run's config (`TrainConfig`, `packages/train/src/whitechapel/train/train_config.py`), filled with different values. An experiment's run is a league's run with its values written by hand.
- **One difference.** The configs of an experiment are the same file but for the key under test (and the run's label). Everything else (the start network, the opponents, the budget) stays put, so a difference in the results is the key's.
- **A baseline, run twice.** One config is the baseline, run twice: a run without a `seed` draws a fresh one, so the two runs differ in nothing but chance, and the gap between them is the noise. A candidate is better only by more than that gap.
- **Files:** `packages/train/config/experiments/<experiment>/<run>.toml`, each with a comment line saying the hypothesis it tests.

```
make train ARGS="--config packages/train/config/experiments/police-shapers/pursuit.toml"
```

`make train` reads `packages/train/config/train.toml` unless `--config` names another file; a flag typed after it wins over the file. A run takes the machine's memory as a league's run of the same side and workers does (the [training manual](training-manual.md), section 3).

## A run: one side, one objective

A training run is one stateless thing the trainer does for one side: it changes the side's network by an **objective**, evaluates it against its eval opponents, and saves it (`best.pt`, its best evaluation's network, and `last.pt`, the one it ends with).

- **`ppo`** plays the training opponents, collects, learns (masked PPO), round after round, evaluated every `eval-every` decisions of its budget (and once before it learns: its start network), until the budget is spent or its patience runs out (below). The league's runs and the network selection's rounds are ppo runs.
- **`imitate`** copies a teacher's moves: round 1 from the teacher's own games against the training opponents (in turn), each round after it (DAgger) from the network's own games, which the teacher labels ([imitation learning](imitation-learning.md)). It evaluates after each round, against the eval opponents, and its teacher once on the same games (`eval/teacher_win_rate`). Its rounds and each round's epochs stop on their own once they gain nothing beyond noise. A league's warm-up is an imitate run.

**Patience: a PPO run stops on no progress.** Once `patience` evaluations in a row (3 by default) show no gain beyond noise over the reference, the last evaluation that counted as a gain (at first, the start network's), the run stops. A gain is a rate above the reference's by more than two standard errors of their difference (the trainer's one rule, the one an imitation's epochs stop by): about 7 points at 400 games, 8 at 300. The reference is fixed until a gain moves it, so slow, steady progress adds up against it (40%, 44%, 48%: the 48% gains) instead of being stopped, and a lucky high evaluation raises no bar. The slowest progress a run keeps is about that margin over `patience` evaluations: at the default 3, about 2.3 points an evaluation; 0 always trains the whole budget. The run logs why it ended ("budget spent", or "no progress since N decisions"), records it in TensorBoard (`stopped`) and in its last checkpoint, and keeps its best and last checkpoints as always. This is not the early stop the first league lost by ([rl-review](rl-review.md), "Why whole budgets"): that one stopped a run once it **passed** a hurdle, so runs that were still learning ended after a fifth of their budget, copies of their parents. Patience stops a run only once it has **stopped learning**: the budget it saves is the part that would have bought nothing. A league's runs still train their whole budget (patience 0), since it keeps their last networks whatever their evaluations say and its evaluations only measure them.

## The run config: two layers

A run config has two layers in one file. Each key is a flag of `make train` without its dashes, and a table prefixes its keys (`budget` under `[police.ppo]` is `--police-ppo-budget`); `make train ARGS=--help` lists them all with their defaults.

**The top: what this run is.**

| Key | Default | What it does |
|---|---|---|
| `game` | | the game, by the name it registers (`whitechapel`) |
| `side` | the game's first | the side trained: its table below is the run's |
| `objective` | `ppo` | `ppo` (play and learn) or `imitate` (copy the side's teacher) |
| `training-opponents` | `["random"]` | what it trains against, one drawn per game by weight: each `spec` or `spec:weight`, a bot's name or a checkpoint `.pt`; weights left out are even (an imitation's teacher plays them in turn: no weights). `opponent = "x"` is short for one |
| `eval-opponents` | the training opponents | what its evaluations play, the same way |
| `eval-games` | 100 | games an evaluation plays, whatever the objective, shared among the eval opponents by weight (300 over 4 opponents: about 75 each, ±11 points on each one's rate, ±6 on the total) |
| `episode` | a PPO run's: the game's shortest; an imitation's: the whole game | `night` or `game` for Whitechapel (an imitation copies whole games) |
| `metric` | `win` | the rate the run is measured by (`arrest` for Whitechapel's police) |
| `envs` | 7 | worker processes, for training and again for evaluation |
| `seed` | a fresh one | the run's seed, its training and evaluation games: set it to repeat a run; left out, each run draws its own, kept in its record (TensorBoard's config text, the checkpoints' meta) |
| `fixed-seed` | none | a pipeline check: replay this one game every episode |
| `run-label` | none | the start of the run's name (`<label>-police-vs-...-<time>`): name the runs of an experiment by what they test, so two started in the same second never collide |
| `[rewards]`: `outcome`, `night-outcome` | 1, 0.25 | the whole game's rewards: the outcome, and each night Jack gets home |

**One table per side,** with the same key paths as a league's side, every key without the side's name (the table names it). The run uses the table of the side it trains; the other side's is read and checked, unused.

| Key | Default | What it does |
|---|---|---|
| `[<side>]`: `start` | none | the checkpoint the run starts from (its network shape too); left out, a new network of the side's `[<side>.actor]` and `[<side>.critic]` shape |
| `[<side>.rewards]`: `shaper`, `gamma` | Jack's `home` and 0.99, the police's `pursuit` and 1 | the side's reward shaper by name (rl-review section 4; `none`: no shaping) and its discount. The game maps them onto its own reward settings (`Game.rewardsFor`); a key the side hasn't got, or a shaper it has none of, is refused when the file loads |
| `[<side>.ppo]`: `budget` | 300,000 | a PPO run's budget, in the learner's decisions; 0 evaluates the start network only |
| `[<side>.ppo]`: `eval-every` | 20,000 | decisions between evaluations: the points of the learning curve |
| `[<side>.ppo]`: `patience` | 3 | stop once this many evaluations in a row gain nothing beyond noise over the last gain (above); 0: the whole budget |
| `[<side>.ppo]`: `learning-rate`, `gae-lambda`, `clip`, `entropy`, `value-weight`, `max-grad-norm`, `buffer`, `collect-steps`, `repetitions`, `batch-size` | PPO's defaults | PPO's settings (rl-review section 4) |
| `[<side>.imitate]`: `teacher` | none | what an imitate run copies: a policy's name or a checkpoint `.pt` |
| `[<side>.imitate]`: `max-rounds` | 1 | the most rounds it copies in: 1 from the teacher's own games, more on the network's own (DAgger); a cap, the rounds stop sooner once one gains nothing beyond noise. How much a round records is the game's (`Game.warmUp`) |
| `[<side>.auxiliary]`: `passes`, `learning-rate`, `weight`, `clone-weight` | the step's defaults | the auxiliary step, for an actor with auxiliary heads ([auxiliary heads](auxiliary-heads.md)) |
| `[<side>.actor]`, `[<side>.critic]`: `net`, `layers`, `hidden`, `head-width`, `head-layers`, `auxiliary` | gnn, 3 layers, 64 wide; the critic the actor's | a new network's shape (every network family's shape options), when there is no `start` |

**Opponents and their weights.** `training-opponents` and `eval-opponents` are lists of `spec` or `spec:weight`: a bot's name or a checkpoint's path, and its share of the games (normalised: 1 each is an even mix; left out, a weight is 1). Each game's opponent is drawn by weight. A weighted mix:

```toml
training-opponents = [
    "training/leagues/fast4/runs/league-fast4-g2-league-exploiter-jack-vs-nash-mix-gnn2h128-game-init-20261217-124127/last.pt:0.63",
    "training/leagues/fast4/runs/league-fast4-g5-league-exploiter-jack-vs-nash-mix-gnn2h128-game-init-20261221-081527/last.pt:0.18",
    "evasive:0.19",
]
```

The league fills exactly this for each of its runs, from its rules: each member of the role's mix (the opponents' Nash mix, a main's self-play and verification shares, an exploiter's target and curriculum) with its weight; the run's record keeps them.

## Reading the results

Each run writes to TensorBoard (`make tensorboard` here, `make tunnel` for srv's) under `training/logs/tb/<run>/`, and its checkpoints to `training/checkpoints/<run>/`.

- **The learning curve per eval opponent:** `eval/<opponent>/win_rate`, one point per evaluation (a bot by its name, a checkpoint by the last parts of its path: `fast4-deploy-jack`). Filter TensorBoard's runs by the experiment's label to see its runs side by side.
- **The total:** `eval/win_rate`, every eval opponent's games together, the opponents drawn by weight. The run's best checkpoint and its patience go by it. `eval/random_win_rate` is a random learner's against the same opponents, and an imitation's `eval/teacher_win_rate` its teacher's.
- **Why it ended:** the `stopped` text in TensorBoard and the console's last lines: its budget spent, or no progress since a number of decisions (patience); an imitation's rounds done.
- **The end rates:** each curve's last point, the network the run ends with (`last.pt`, which a league would keep).
- **The noise:** the baseline's two runs. Compare a candidate's end rates (and the shape of its curves) with both: better than the baseline only where it is above both of them by more than their gap. Against one opponent alone, an evaluation of 75 games is ±11 points, so a single opponent's curve says less than the total.
- **The training opponent and the others:** a run that gains against the opponent it trains against and loses against the others has learned that opponent, not the game.

## Adding a shaper

A shaper is one formula for one side's rewards (`packages/env/src/whitechapel/env/rl/shaping/`):

1. **Measure its movement first**, as [When a side stops learning](stalled-learning.md) did for the formation potentials: how well it predicts a night's outcome on recorded games, and how much it moves a decision. A formula that predicts nothing has nothing to teach.
2. **One class, its own file:** a `Shaper` subclass registered by side and name (`@SHAPERS.register(Side.police, "name")`), with
   - `formula(game)`: the unscaled potential, made of the terms in `terms.py` (Jack's distance home, the officers' distances to Jack and his way home, the belief at his spot and hideout, P_block, the interception); a new fact of the game is a new term there;
   - `scaleFactor()`: its size, a constant with the reason beside it. Match its movement to an existing shaper's: a formula that moves twice as much a decision gets half the scale.
3. **A test** that its potential is its scale factor times its formula (every registered shaper gets one: `packages/env/tests/rl/test_shaping.py`).
4. **An experiment:** its run next to the baseline's, `[police.rewards] shaper = "<name>"` (or `[jack.rewards]`).

Its potential may read what the side can't see (Jack's true spot): a reward is never an input to the policy. Whatever the formula, a night's shaping adds up to zero (rl-review section 4), so a shaper only moves reward earlier: it can make the right moves easier to find, never change which play is best.

## The first experiment: police shapers

`packages/train/config/experiments/police-shapers/`: **does the formation shaper teach the police more than no shaping and more than today's `pursuit`?** The police from fast4's base (`[police] start = "training/leagues/fast4/base/police.pt"`) train by PPO up to 150,000 decisions of whole games against fast4's Jack pick, evaluated every 50,000 decisions on 300 games against fast4's, fast3's and fast1's Jack picks and the evasive bot (even weights), with the police's PPO settings of fast4 (8,192 decisions an update, λ 0.99) and the default patience (3). Each file's `[jack]` table is complete (fast4's Jack pick, its `home` shaper and 0.99), though the runs train the police.

| Run | `[police.rewards] shaper` | Hypothesis |
|---|---|---|
| `none` | `none` | the baseline: the outcomes alone; run it twice, the gap between its two runs is the noise |
| `pursuit` | `pursuit` | today's shaping, the one the leagues train with: a new shaper must do better than it, not only better than none |
| `formation` | `formation` | how well the whole formation is placed to block Jack's way home or arrest him teaches the police better than pursuit |

The formation shaper pulls as hard as `pursuit`, on average: its two terms are weighted 0.8 and 0.2 (P_block moves about 0.005 a police decision, P_arrest about 0.043, so arresting carries about two thirds of the pull), and its scale, 2.1, matches pursuit's movement (about 0.0132 a decision, against the formula's 0.0063; 100 games of fast4's generation 6 police against Jack's Nash mix). It moves less often (16% of police decisions, against pursuit's 43%), in larger steps: part of what the experiment tests.
