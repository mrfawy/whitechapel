# Selectors

How the training chooses between settings: a **selector** runs the trainer for each of its candidates, measures the runs, and keeps the best. The league, the network selector, the shaper selector and showdown are selectors with different candidates and rules; the trainer underneath them does one stateless run at a time. Where they sit in the training cycle is in the [training manual](training-manual.md), "How the training is organised"; why the learning works as it does is in [`rl-review.md`](rl-review.md).

## What a selector is

**A process with rules over trainer runs.** Each of its candidates becomes one or more runs of the trainer (`train.run`, `packages/train/src/whitechapel/train/train.py`), each a run config (`TrainConfig`) it fills from its own rules; it measures the runs (their evaluations, or matches between their networks: `train/matches/`) and keeps the best by a verdict beyond noise.

| Selector | Its candidates | Its rules | Command | Folder (under `training/`) | Its verdict |
|---|---|---|---|---|---|
| **league** | the players it creates, generation after generation | a warm-up (imitate runs), then per generation the roles' ppo runs, matches between every player, Nash mixes, pruning | `make league` | `leagues/<name>/` | learning or stalling; the deployment pick |
| **network selector** | network shapes, per side | a warm-up copy each, then rounds of the same budget against the other side's Nash mix, a payoff matrix, drops | `make network-select` | `network_selections/<name>/` | the candidates level with the best, the cheapest of them |
| **shaper selector** | one side's reward shapers | one ppo run per shaper, the same run but for its shaper | `make shaper-select` | `shaper_selections/<name>/` | better, level or worse than the baseline; the best of the better |
| **showdown** | leagues' deployment picks | one evaluation-only run (budget 0) per first-side pick against every second-side pick | `make showdown` | `showdowns/<leagues>/` | each side's strongest pick, clearly or level |

They read alike, so that a person or the research loop can run any of them by its config and read its report:

- **A config**, `packages/train/config/<selector>.toml`: the selector's keys, and the run settings its runs share (the shaper selector's is a whole run config, below). `make <command> ARGS=--help` lists the keys with their defaults.
- **A command** with a Makefile target; it resumes where it stopped (a candidate's finished run is kept in its folder and never run again).
- **A folder** under `training/` (`packages/train/src/whitechapel/train/paths.py` names it), with its runs' checkpoints and its records.
- **A report** with a verdict (`report.txt` in its folder, printed too), where "beyond noise" is the trainer's one rule: a difference above two standard errors of itself (`train/estimate.py`).

Every run of every selector goes through `train.run` (several side by side through `train/parallel_runs.py`, one worker process each), and every evaluation game through the trainer's evaluation or the matches layer: no selector has a training loop or game-playing code of its own.

## A run: one side, one objective

A training run is one stateless thing the trainer does for one side: it changes the side's network by an **objective**, evaluates it against its eval opponents, and saves it (`best.pt`, its best evaluation's network, and `last.pt`, the one it ends with). It returns its rates, why it stopped, and every evaluation with each eval opponent's record apart, which a selector reads.

- **`ppo`** plays the training opponents, collects, learns (masked PPO), round after round, evaluated every `eval-every` decisions of its budget (and once before it learns: its start network), until the budget is spent or its patience runs out (below). The league's runs, the network selector's rounds and the shaper selector's candidates are ppo runs; a budget of 0 only evaluates its start network (showdown's rows).
- **`imitate`** copies a teacher's moves: round 1 from the teacher's own games against the training opponents (in turn), each round after it (DAgger) from the network's own games, which the teacher labels ([imitation learning](imitation-learning.md)). It evaluates after each round, against the eval opponents, and its teacher once on the same games (`eval/teacher_win_rate`). Its rounds and each round's epochs stop on their own once they gain nothing beyond noise. A league's warm-up and a network selector's warm-up copies are imitate runs.

**Patience: a PPO run stops on no progress.** Once `patience` evaluations in a row (3 by default) show no gain beyond noise over the reference, the last evaluation that counted as a gain (at first, the start network's), the run stops. A gain is a rate above the reference's by more than two standard errors of their difference (the trainer's one rule, the one an imitation's epochs stop by): about 7 points at 400 games, 8 at 300. The reference is fixed until a gain moves it, so slow, steady progress adds up against it (40%, 44%, 48%: the 48% gains) instead of being stopped, and a lucky high evaluation raises no bar. The slowest progress a run keeps is about that margin over `patience` evaluations: at the default 3, about 2.3 points an evaluation; 0 always trains the whole budget. The run logs why it ended ("budget spent", or "no progress since N decisions"), records it in TensorBoard (`stopped`) and in its last checkpoint, and keeps its best and last checkpoints as always. This is not the early stop the first league lost by ([rl-review](rl-review.md), "Why whole budgets"): that one stopped a run once it **passed** a hurdle, so runs that were still learning ended after a fifth of their budget, copies of their parents. Patience stops a run only once it has **stopped learning**: the budget it saves is the part that would have bought nothing. A league's runs still train their whole budget (patience 0), since it keeps their last networks whatever their evaluations say and its evaluations only measure them.

## The run config: two layers

A run config has two layers in one file. Each key is a flag of `make train` without its dashes, and a table prefixes its keys (`budget` under `[police.ppo]` is `--police-ppo-budget`); `make train ARGS=--help` lists them all with their defaults. `make train` runs one (`packages/train/config/train.toml`, or another file's with `ARGS="--config <file>"`; a flag typed after it wins over the file); a shaper selection's config is one too. A run takes the machine's memory as a league's run of the same side and workers does (the [training manual](training-manual.md), section 3).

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
| `run-label` | none | the start of the run's name (`<label>-police-vs-...-<time>`), so two runs started in the same second never collide; a selector labels its runs itself |
| `[rewards]`: `outcome`, `night-outcome` | 1, 0.25 | the whole game's rewards: the outcome, and each night Jack gets home |

**One table per side,** with the same key paths as a league's side, every key without the side's name (the table names it). The run uses the table of the side it trains; the other side's, when there is one, is read and checked, unused.

| Key | Default | What it does |
|---|---|---|
| `[<side>]`: `start` | none | the checkpoint the run starts from (its network shape too); left out, a new network of the side's `[<side>.actor]` and `[<side>.critic]` shape |
| `[<side>.rewards]`: `shaper`, `gamma` | Jack's `home` and 0.99, the police's `pursuit` and 1 | the side's reward shaper by name (rl-review section 4; `none`: no shaping) and its discount. The game maps them onto its own reward settings (`Game.rewardsFor`); a key the side hasn't got, or a shaper it has none of, is refused when the file loads |
| `[<side>.ppo]`: `budget` | 300,000 | a PPO run's budget, in the learner's decisions; 0 evaluates the start network only |
| `[<side>.ppo]`: `eval-every` | 50,000 | decisions between evaluations: the points of the learning curve. Kept as whole rounds of `collect-steps` (PPO learns only after a round's collection), and the budget buys whole spacings: 150,000 at 50,000 with rounds of 8,192 is three spacings of six rounds (147,456 decisions), so a run never trains past its budget by more than part of a round |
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

## Reading a run

Each run writes to TensorBoard (`make tensorboard` here, `make tunnel` for srv's) under `training/logs/tb/<run>/`, and its checkpoints to its selector's folder (`training/checkpoints/<run>/` for a run by hand).

- **The learning curve per eval opponent:** `eval/<opponent>/win_rate`, one point per evaluation (a bot by its name, a checkpoint by the last parts of its path: `fast4-deploy-jack`). Filter TensorBoard's runs by a selection's name to see its runs side by side.
- **The total:** `eval/win_rate`, every eval opponent's games together, the opponents drawn by weight. The run's best checkpoint and its patience go by it. `eval/random_win_rate` is a random learner's against the same opponents, and an imitation's `eval/teacher_win_rate` its teacher's.
- **Why it ended:** the `stopped` text in TensorBoard and the console's last lines: its budget spent, or no progress since a number of decisions (patience); an imitation's rounds done.
- **The training opponent and the others:** a run that gains against the opponent it trains against and loses against the others has learned that opponent, not the game. Against one opponent alone, an evaluation of 75 games is ±11 points, so a single opponent's curve says less than the total.

## The league

The long investment: a warm-up (an imitate run per side, `training/curricula/<name>/`), then generations in which each side's main and exploiters train one ppo run each against mixes the league's rules fill (the Nash mix, self-play, verification, an exploiter's target), every new player plays every other (matches, `train/matches/`), the meta-game's Nash mixes are solved, players are pruned, and the deployment pick is the side's best against the other side's Nash mix. Its verdicts: whether each side still learns (`make league-report`), and its picks (`make league-best`). Its rules step by step are in [the league](rl-review.md#6-phase-2-the-league-r63); running one is the [training manual](training-manual.md), sections 1 to 7.

## The network selector

Which networks to play, before a league commits to one: each side's candidates are every combination of the shape values its tables list (`packages/train/config/network_select.toml`). Each candidate is warmed up alike (an imitate run copying the side's teacher, every candidate of a side from the same recording), then trains in rounds, the same budget each, against the other side's Nash mix; after each round every candidate plays every one of the other side's on fixed games (a payoff matrix), the Nash mixes are recomputed, and a candidate clearly behind its side's best for `drop-after` rounds in a row is dropped. The rounds stop once the mixes are stable or after `max-rounds`. Its verdict: the candidates level with the best on their mean over the rounds, and the cheapest of them to train, the pick when nobody is clearly better. Its keys and report: the [training manual](training-manual.md), section 8.

## The shaper selector

Which of a side's reward shapers teaches it best, on a short budget: `packages/train/config/shaper_select.toml`, `make shaper-select` (`make remote-shaper-select` on srv), `make shaper-select ARGS=--report` for its report so far.

- **Its config is a run config** (above: every key of `make train`'s, which every candidate's run shares) **and the selector's own keys:** `name` (its folder, `training/shaper_selections/<name>/`, and the start of its runs' labels), `shapers` (the trained side's, by name), `baseline` (one of them, the one the others are measured against: usually `none`) and `parallel` (runs at a time, each with the run config's `envs` workers twice over). The file sets no `[<side>.rewards] shaper` itself: each candidate's is its own, and the side's other reward keys (`gamma`) are every candidate's.
- **One run per shaper, differing in it alone:** each candidate's run is the run config with the side's shaper set to its own (through the game's `Game.rewardsFor`, which refuses a shaper the side has none of when the file loads) and its label `<name>-<shaper>`. Every run has the same seed, so they start on the same games; the seed is kept with the shapers when the selection starts (`selection.json`), so a resumed selection plays the games it started with, and other shapers need a new name.
- **Resumable:** each finished run's record (`candidates/<shaper>.json`: its run, its last checkpoint, why it stopped, every evaluation with each eval opponent's record) is kept in the folder, and a resumed selection runs only the candidates without one. The runs' checkpoints are under `runs/`.
- **The verdict:** a candidate's final rate (its last evaluation, every eval opponent's games together: the network it ends with) minus the baseline's, with two standard errors of that difference: **better** above them, **worse** below, **level** within. At 300 games a rate near 50% is ±6 points, the difference of two ±8. **The selection** is the candidate with the highest final rate among those better than the baseline, or "none beats the baseline".
- **What the noise leaves out:** the margin is the evaluation's chance (which games were played), not the training's (another seed would train another network). A verdict just past the margin is worth confirming with a second selection under another name and seed before a league is spent on it.

**The report** (`report.txt`, printed when the selection ends): what every candidate's run is, then per candidate its run, its minutes and why it stopped, its evaluations (every `eval-every`: the total and each eval opponent's rate, each ± two standard errors), its final rate, and its gain over the baseline with the gain's noise and the verdict; last the selection. `curves.png` beside it draws each candidate's total rate by the decisions it trained, one line each.

```
<shaper>: run <its run>, <minutes> minutes; stopped: <budget spent | no progress since N decisions ...>
    decisions       total  fast4-deploy-jack  fast3-deploy-jack  fast1-deploy-jack     evasive
            0   <rate> ± <noise>      ...
       50,000   ...
  final <rate> ± <noise>; over the baseline <gain> ± <noise> points: <better | level | worse>
...
selection: <the best of those better> | none beats the baseline (<baseline>)
```

A shaper that wins goes into a league under the same key, `[<side>.rewards] shaper`.

## Showdown

Leagues' deployment picks against each other, evaluations only: `packages/train/config/showdown.toml` (`leagues`, `games` per pair, `seed`, `envs`), `make showdown`. For every league's pick of the game's first side (Whitechapel: Jack), one trainer run with a budget of 0, its start network the pick, evaluated on whole games against every league's pick of the second side, evenly weighted (`eval-games` = `games` × the leagues). Its table (`training/showdowns/<leagues>/report.txt`) is the first side's win rate against each, from the run's record of each eval opponent, ± two standard errors: read by column, against the same second side the better first side wins more; by row, against the same first side the better second side lets it win less. Under it, each side's verdict: its strongest pick on average over the other side's (the first side's along its row, the second side's down its column), and whether it is clearly the strongest or level with others.

Every row's run has the same seed, so every row's evaluation starts on the same games. Within a row, each game's opponent is drawn by weight, so a pair plays about `games` games, not exactly, and two rows' pairs don't play the same setups game for game. Compare leagues trained on the same warm-up for the same number of generations (rl-review section 8).

## Adding a shaper

A shaper is one formula for one side's rewards (`packages/env/src/whitechapel/env/rl/shaping/`):

1. **Measure its movement first**, as [When a side stops learning](stalled-learning.md) did for the formation potentials: how well it predicts a night's outcome on recorded games, and how much it moves a decision. A formula that predicts nothing has nothing to teach.
2. **One class, its own file:** a `Shaper` subclass registered by side and name (`@SHAPERS.register(Side.police, "name")`), with
   - `formula(game)`: the unscaled potential, made of the terms in `terms.py` (Jack's distance home, the officers' distances to Jack and his way home, the belief at his spot and hideout, P_block, the interception); a new fact of the game is a new term there;
   - `scaleFactor()`: its size, a constant with the reason beside it. Match its movement to an existing shaper's: a formula that moves twice as much a decision gets half the scale.
3. **A test** that its potential is its scale factor times its formula (every registered shaper gets one: `packages/env/tests/rl/test_shaping.py`).
4. **A shaper selection:** its name in `shapers` next to the baseline and today's shaper, under a new selection `name`.

Its potential may read what the side can't see (Jack's true spot): a reward is never an input to the policy. Whatever the formula, a night's shaping adds up to zero (rl-review section 4), so a shaper only moves reward earlier: it can make the right moves easier to find, never change which play is best.

## Adding a selector

A new kind of candidate (a PPO setting, an opponent mix) is a new selector, built as the others are, in `packages/train/src/whitechapel/train/<name>_select/` (the shaper selector is the smallest to copy):

1. **A config class** whose tunable fields are options (`core/option.py`), with the run settings its runs share as a run config (`train.addRunOptions` and `train.configOf`, so no run key is defined twice), checked when it loads.
2. **A command** (`__main__.py`: `--config`, `--report`) and a Makefile target; its folder in `train/paths.py`.
3. **Its runs:** one `TrainConfig` per candidate's run, labelled `<name>-<candidate>`, handed to `train.run` through `train/parallel_runs.py` (`trainJobs`), the trainer injected so its tests pass fakes. It knows no game: what a game decides comes through `core`'s protocols (`Game.rewardsFor`, `Game.sides`, ...).
4. **Its records**, one per finished candidate in its folder, so it resumes without running one again; and what it must keep from its start to stay comparable (its seed, its candidates), refusing a change.
5. **Its report** with a verdict beyond noise (`train/estimate.py`, `WinRecord`), saved and printed; a plot if a curve says more than the numbers.
6. **Tests on the toy game** (`whitechapel.toy`): its runs differ only as its rules say, it resumes, its verdicts from fixed results. A section here.

## The first shaper selection: police shapers

`packages/train/config/shaper_select.toml`, `police-shapers-1`: **does the formation shaper teach the police more than no shaping and more than today's `pursuit`?** The police from fast4's base (`[police] start = "training/leagues/fast4/base/police.pt"`) train by PPO up to 150,000 decisions of whole games against fast4's Jack pick, evaluated every 50,000 decisions on 300 games against fast4's, fast3's and fast1's Jack picks and the evasive bot (even weights), with the police's PPO settings of fast4 (8,192 decisions an update, λ 0.99) and the default patience (3).

| Shaper | Hypothesis |
|---|---|
| `none` | the baseline: the outcomes alone |
| `pursuit` | today's shaping, the one the leagues train with: a new shaper must do better than it, not only better than none |
| `formation` | how well the whole formation is placed to block Jack's way home or arrest him teaches the police better than pursuit |

The formation shaper pulls as hard as `pursuit`, on average: its two terms are weighted 0.8 and 0.2 (P_block moves about 0.005 a police decision, P_arrest about 0.043, so arresting carries about two thirds of the pull), and its scale, 2.1, matches pursuit's movement (about 0.0132 a decision, against the formula's 0.0063; 100 games of fast4's generation 6 police against Jack's Nash mix). It moves less often (16% of police decisions, against pursuit's 43%), in larger steps: part of what the selection tests.
