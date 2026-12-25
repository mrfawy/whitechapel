# Selectors

How the training chooses between settings: a **selector** runs the trainer for each of its candidates, measures the runs, and keeps the best by a verdict beyond noise. Where selectors sit among the layers is in [architecture](architecture.md#the-layers); why the learning works as it does is in the [learning design](learning-design.md).

## What a selector is

**A process with rules over trainer runs.** Each candidate becomes one or more runs of the trainer (`train.run`, `train/train.py`), each a run config (`TrainConfig`) the selector fills by its own rules. A difference counts once it is above two standard errors of itself (`train/estimate.py`).

There are two: the **league**, its own process with its own rules ([architecture](architecture.md#5-the-league-trainleague), the [training manual](training-manual.md)), and the **selection**, a run config with one setting varied over values. A selection is one class, `Selector` (`train/selection/selector.py`), which does all its work. Each **kind** of selection is a small subclass that says only what differs:

1. **the key it varies** (`[police.rewards] shaper`, `[police.actor]`), and how a value sets it in the shared run;
2. **how its values parse and are labelled** (a shaper's name; a table of actor keys, labelled by the network's name);
3. **its preparation** before a trial: a run whose network the trial starts from (none by default).

| Kind | It varies | Its values and labels | Its preparation |
|---|---|---|---|
| **`shaper`** | `[<side>.rewards] shaper` | the side's shapers, by name, checked against the game when the config loads | none |
| **`network`** | `[<side>.actor]` | tables of actor keys (`{net = "gnn", layers = 2, hidden = 64}`), labelled by the network's name (`gnn2x64`) | with a teacher in the shared run, a warm-up for every candidate, the baseline too; without, none |

The kinds are a registry (`SELECTORS`, `train/selection/selector_registry.py`): a kind registers itself by name (`@SELECTORS.register("shaper")`), and its package names its module in the `thoth.selectors` entry points of its `pyproject.toml`. A selection's config names its kind (`selector = "shaper"`).

| Selector | Command | Folder (under `training/`) | Its verdict |
|---|---|---|---|
| **league** | `make league` | `leagues/<name>/` | learning or stalling; the deployment pick |
| **selection** | `make select ARGS="--config packages/train/config/selections/<name>.toml"` | `selections/<name>/` | each candidate better, level or worse than the baseline; the best of the better |

No selector has a training loop or game-playing code of its own: every run goes through `train.run` (several side by side through `train/parallel_runs.py`), and every evaluation game through the trainer's evaluation or the matches layer.

## The run config: two layers

A run config has two layers in one file. Each key is a flag of `make train` without its dashes, and a table prefixes its keys (`budget` under `[police.ppo]` is `--police-ppo-budget`); `make train ARGS=--help` lists them all with their defaults. `make train` runs one (`packages/train/config/train.toml`, or another file's with `ARGS="--config <file>"`; a flag typed after it wins over the file); a selection's config is one too, with the selector's keys beside it. A run takes the machine's memory as a league's run of the same side and workers does (the [training manual](training-manual.md), section 3).

**The top: what this run is.**

| Key | Default | What it does |
|---|---|---|
| `game` | | the game, by the name it registers (`whitechapel`) |
| `side` | the game's first | the side trained: its table below is the run's |
| `objective` | `ppo` | `ppo` (play and learn) or `imitate` (copy the side's teacher) |
| `training-opponents` | `["random"]` | what it trains against, one drawn per game by weight: each `spec` or `spec:weight`, a bot's name or a checkpoint `.pt`; weights left out are even (an imitation's teacher plays them in turn: no weights). `opponent = "x"` is short for one |
| `eval-opponents` | the training opponents | what its evaluations play, the same way |
| `eval-games` | 100 | games an evaluation plays, whatever the objective, each eval opponent its exact share by weight in whole games (300 over 4 even opponents: 75 each, ±11 points on each one's rate, ±6 on the total) |
| `episode` | a PPO run's: the game's shortest; an imitation's: the whole game | `night` or `game` for Whitechapel (an imitation copies whole games) |
| `metric` | `win` | the rate the run is measured by (`arrest` for Whitechapel's police) |
| `envs` | 7 | worker processes the run trains in |
| `eval-workers` | `envs` | worker processes an evaluation plays its games in: each eval opponent's games are split among them, so all of them play even against one opponent |
| `seed` | a fresh one | the run's seed, its training and evaluation games: set it to repeat a run; left out, each run draws its own, kept in its record (TensorBoard's config text, the checkpoints' meta) |
| `fixed-seed` | none | a pipeline check: replay this one game every training episode (its evaluations play the run's evaluation games, as every run's) |
| `run-label` | none | the start of the run's name (`<label>-police-vs-...-<time>`), so two runs started in the same second never collide; a selector labels its runs itself |
| `[rewards]`: `outcome`, `night-outcome` | 1, 0.25 | the whole game's rewards: the outcome, and each night Jack gets home |

**One table per side,** with the same key paths as a league's side, every key without the side's name (the table names it). The run uses the table of the side it trains; the other side's, when there is one, is read and checked, unused.

| Key | Default | What it does |
|---|---|---|
| `[<side>]`: `start` | none | the checkpoint the run starts from (its network shape too); left out, a new network of the side's `[<side>.actor]` and `[<side>.critic]` shape |
| `[<side>.rewards]`: `shaper`, `gamma` | Jack's `home` and 0.99, the police's `pursuit` and 1 | the side's reward shaper by name (learning design, section 3; `none`: no shaping) and its discount. The game maps them onto its own reward settings (`Game.rewardsFor`); a key the side hasn't got, or a shaper it has none of, is refused when the file loads |
| `[<side>.ppo]`: `budget` | 300,000 | a PPO run's budget, in the learner's decisions; 0 evaluates the start network only |
| `[<side>.ppo]`: `eval-every` | 50,000 | decisions between evaluations: the points of the learning curve. Kept as whole rounds of `collect-steps` (PPO learns only after a round's collection), and the budget buys whole spacings: 150,000 at 50,000 with rounds of 8,192 is three spacings of six rounds (147,456 decisions), so a run never trains past its budget by more than part of a round |
| `[<side>.ppo]`: `patience` | 3 | stop once this many evaluations in a row gain nothing beyond noise over the last gain (below); 0: the whole budget |
| `[<side>.ppo]`: `learning-rate`, `gae-lambda`, `clip`, `entropy`, `value-weight`, `max-grad-norm`, `buffer`, `collect-steps`, `repetitions`, `batch-size` | PPO's defaults | PPO's settings (learning design, section 3) |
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

### How a run trains and ends

A run changes one side's network by its **objective**, evaluates it against its eval opponents, and saves `best.pt` (its best evaluation's network) and `last.pt` (the one it ends with). It returns its rates, why it stopped, and every evaluation with each eval opponent's record apart, which a selector reads.

**The evaluation is one, whatever the objective** (`train/run_evaluator.py`): the network is saved as the evaluation's checkpoint (`evaluations/<decisions>.pt`) and plays matches (`train/evaluation_matches.py`, the matches layer) against each eval opponent:

- **exact shares:** each eval opponent plays its share of `eval-games` by weight, in whole games (weights 2 and 1 over 300 games: 200 and 100);
- **seeds from the run's seed:** each opponent's game g on the seed drawn from the run's `seed` and the opponent's place in `eval-opponents`, plus g, so runs of one seed (a selection's candidates, a warm-up and its trial) play the same evaluation games, every evaluation of a run the same ones, and the side's `random` bot (the baseline, `eval/random_<metric>_rate`, played once) and an imitation's teacher those too;
- **the run's episode:** each game is the run's `episode` (a run on nights is evaluated on nights);
- **sampled moves,** as the network plays in training, from each game's own random stream (a network seeds its sampling at each game's start from the game's seed), so a game's moves depend only on its seed and its players;
- in `eval-workers` worker processes (left out: the run's `envs`): each opponent's games split into as many runs of consecutive games as there are workers (near-equal, the first ones taking the remainder; fewer runs when it has fewer games), each a match, joined back in game order. The records and traces are the same however many workers play them.

With `telemetry` on, the matches are traced (`traces/eval-<decisions>`, the learner named by its checkpoint).

- **`ppo`** plays the training opponents, collects, learns (masked PPO), round after round, evaluated once before it learns and every `eval-every` decisions, until the budget is spent or its patience runs out. The run drives Tianshou's epochs itself, an epoch the decisions between two evaluations; Tianshou evaluates nothing. A budget of 0 only evaluates its start network (comparing leagues' picks: the [how-to](howto.md#compare-leagues-picks)).
- **`imitate`** copies a teacher: round 1 from the teacher's own games against the training opponents (in turn), each later round (DAgger) from the network's own games, which the teacher labels ([imitation learning](imitation-learning.md)). It evaluates after each round, and its teacher once on the same games (`eval/teacher_win_rate`). Its rounds and each round's epochs stop once they gain nothing beyond noise.

**Patience: a PPO run stops on no progress** (`train/patience.py`). Once `patience` evaluations in a row show no gain beyond noise over the reference, the run stops. The reference is the last evaluation that counted as a gain (at first, the start network's), and a gain is a rate above it by more than two standard errors of their difference: about 7 points at 400 games, 8 at 300. A fixed reference lets slow, steady progress add up (40%, 44%, 48%: the 48% gains), and a lucky high evaluation raises no bar. At the default 3 the slowest progress a run keeps is about 2.3 points an evaluation; 0 always trains the whole budget. Why it ended goes to the log, TensorBoard (`stopped`) and the last checkpoint. It stops a run that has **stopped learning**, never one that passed a hurdle: that early stop ended runs still learning ([learning design](learning-design.md#5-the-league), section 5).

## A selection

One setting tried at a few values on a short budget, everything else the same: `make select ARGS="--config packages/train/config/selections/<name>.toml"` runs it (`make remote-select` with the same `ARGS` on srv, in tmux session `select`), and `--report` after the file in `ARGS` prints its report so far.

**One candidate per value.** A candidate's trial is the shared run with its value set, labelled `<name>-<label>`. Every candidate's runs, preparation and trial, have the same seed, so they play the same games until their value sets them apart; the seed is kept with the kind and the labels when the selection starts (`selection.json`), so a resumed selection plays the games it started with, and other values (or another kind) under the same name are refused.

**In order:** every candidate's preparation, if its kind has one (one after another, in the command's process), then the trials, `parallel` at a time. Each finished preparation and trial is recorded at once (`preparations/<label>.json`, `candidates/<label>.json`), so a stopped selection resumes with what is not done, and never runs a recorded one again. The runs' checkpoints are under `runs/`.

**Checked when the config loads:** at least 2 values, each label once, the baseline one of them; the shared run a ppo run with no `run-label` (the selection labels its runs) that does not set the varied key itself; each value parsed and its run built (a shaper the side hasn't got, an actor key no network has are refused before anything runs).

### The selector config

**A run config** (above: every key of `make train`'s), which every candidate's run shares, **and the selector's own keys:**

| Key | Default | What it does |
|---|---|---|
| `selector` | | the kind, by the name it registers: `shaper`, `network` |
| `name` | | its folder, `training/selections/<name>/`, and the start of its runs' labels |
| `values` | | the values its kind's key takes, one candidate each: strings, numbers or tables, as the kind reads them (a table in a list reaches the command as its JSON text) |
| `baseline` | | the label of the value the others are measured against |
| `parallel` | 1 | trial runs at a time, each with the run config's `envs` workers, and `eval-workers` more while it evaluates |

### The shaper kind

`selector = "shaper"`, `values` the trained side's shaper names (`["none", "pursuit", "formation"]`), each its own label. A candidate's rewards are the game's for the side with the shared run's reward keys (`gamma`) and its shaper (`Game.rewardsFor`, which refuses a shaper the side has none of when the file loads); the file sets no `[<side>.rewards] shaper` itself. No preparation: the trial starts where the shared run does (its `start`, or a new network). A shaper that wins goes into a league under the same key, `[<side>.rewards] shaper`.

### The network kind

`selector = "network"`, `values` tables of `[<side>.actor]` keys (`net`, `layers`, `hidden`, `head-width`, `head-layers`, `auxiliary`), the keys left out the kind's defaults:

```toml
values = [
    { net = "gnn", layers = 2, hidden = 64, head-width = 64 },
    { net = "gnn", layers = 3, hidden = 128, head-width = 128 },
]
baseline = "gnn2x64h64"
```

Each is labelled by its network's name (`NetworkSpec.name`: `gnn2x64h64`, layers, width and heads). The critic has the actor's shape unless the shared run's `[<side>.critic]` says otherwise (its keys then apply to every candidate, and the name shows it: `gnn2x64h64+gnn2x32`). The shared run sets no `[<side>.actor]` key and no `[<side>] start` (a checkpoint fixes the shape).

**Its preparation, a warm-up when the shared run names a teacher** (`[<side>.imitate] teacher`): a network with random weights learns little by PPO against strong opponents, so every candidate, the baseline too, first copies the teacher the same way: an imitate run (`[<side>.imitate]`: its `teacher` and `max-rounds`) from the teacher's games against the shared run's training opponents, evaluated as the trial is. The teacher is recorded once for every candidate (`SharedDemonstrations`), so all copy the same decisions; each trial then starts from its warm-up's network. A warm-up takes most of an hour on srv; the report gives each one's rate beside its teacher's, so a shape that copied badly shows before its trial is read. Without a teacher no candidate is warmed up: every trial starts from a new network of its shape, against opponents it can learn from. A shape that wins goes into a league: a warm-up of that shape as a side's `base`, or `base = "new"` with the shape as `[<side>.actor]`.

### The report

`report.txt` in its folder, printed when the selection ends: what every candidate's trial is (and its preparation), then per candidate its run, minutes and why it stopped, its preparation (run, minutes, rate, an imitation's teacher rate and agreement), its evaluations (every `eval-every`: the total and each eval opponent's rate, each ± two standard errors), its final rate, and its gain over the baseline with the gain's noise and the verdict; last the choice. `curves.png` beside it draws each candidate's total rate by the decisions its trial trained, one line each.

```
<label>: run <its run>, <minutes> minutes; stopped: <budget spent | no progress since N decisions ...>
  warm-up: run <its run>, <minutes> minutes, its rate <rate>, its teacher's <rate>, agreeing on <share> of its moves; ...
    decisions       total  fast4-deploy-jack  fast3-deploy-jack  fast1-deploy-jack     evasive
            0   <rate> ± <noise>      ...
       50,000   ...
  final <rate> ± <noise>; over the baseline <gain> ± <noise> points: <better | level | worse>
...
selection: <the best of those better> | none beats the baseline (<baseline>)
```

- **The verdict:** a candidate's final rate (its last evaluation, every eval opponent's games together: the network it ends with) minus the baseline's, with two standard errors of that difference: **better** above them, **worse** below, **level** within. At 300 games a rate near 50% is ±6 points, the difference of two ±8.
- **The choice:** the candidate with the highest final rate among those better than the baseline, or "none beats the baseline".
- **What the noise leaves out:** the margin is the evaluation's chance (which games were played), not the training's (another seed would train another network). A verdict just past the margin is worth confirming with a second selection under another name and seed before a league is spent on it. How far apart two runs of the same settings land is not measured yet (it would take the baseline twice, under two seeds, in one selection: one run more); until it is, treat a win within a few points of the margin as narrow and repeat it before it goes into a league.

## Adding a selector

A new setting to select over is a new kind: one file in `packages/train/src/thoth/train/selection/`, a `Selector` subclass registered by name, its module named in the `thoth.selectors` entry points of `packages/train/pyproject.toml`. The base does everything else (the config, the seed, the trials, resuming, the verdicts, the report), so a kind is a few short methods: `variedKey` (the key, as a config names it), `isVariedSet` (whether the shared run sets it), `valueOf` (one value from its text; `valuesOf` when an item stands for several), `labelOf`, `runWith` (the shared run with the value set), and, for a kind that prepares its candidates, `preparationName`, `preparationOf` (the preparation's run) and `preparerOf` (what trains it).

A learning-rate selector, for example, would be registered as `learning-rate` and vary `[<side>.ppo] learning-rate`. Its values are numbers, or a range that stands for several: `values = [{from = 1e-4, to = 1e-3, count = 4, scale = "log"}]`, four rates from 1e-4 to 1e-3 evenly spaced on a log scale. The base reads each item of `values` as one value (`valueOf`) unless the kind's `valuesOf` reads an item as several, so the range is the kind's alone. A sketch (`rangeOf` the rates of a range table):

```python
@SELECTORS.register("learning-rate")
class LearningRateSelector(Selector):
    """Which PPO learning rate the trained side learns best with."""

    def variedKey(self) -> str:
        return f"[{self.shared.side.value}.ppo] learning-rate"

    def isVariedSet(self, args) -> bool:
        return sideOptionsOf(PPOConfig, args, self.shared.side).learningRate != PPOConfig().learningRate

    def valuesOf(self, args) -> tuple[float, ...]:
        """Each item a rate, or a range table of them (from, to, count, scale)."""
        rates: list[float] = []
        for text in self.keys.values:
            item = json.loads(text)
            rates += rangeOf(item) if isinstance(item, dict) else [self.valueOf(args, text)]
        return tuple(rates)

    def valueOf(self, args, text: str) -> float:
        return float(text)

    def labelOf(self, value: float) -> str:
        return f"lr{value:g}"

    def runWith(self, args, value: float) -> TrainConfig:
        return replace(self.shared, ppo=replace(self.shared.ppo, learningRate=value))
```

Its tests play the toy game (`toychase`), as the selection's do (`packages/train/tests/selection/`, where a kind made in the tests, varying `gae-lambda`, runs through the base unchanged): its candidates differ only in its key and label, and what it refuses at load. A section here, and a config in `packages/train/config/selections/`.

## The first selections

**`police-shapers-1`** (`packages/train/config/selections/police-shapers-1.toml`): **does the formation shaper teach the police more than no shaping and more than today's `pursuit`?** The police from fast4's base (`[police] start = "training/leagues/fast4/base/police.pt"`) train by PPO up to 300,000 decisions of whole games against fast4's Jack pick, evaluated every 50,000 decisions (patience does the stopping: a flat candidate ends after about 147,000) on 300 games against fast4's, fast3's and fast1's Jack picks and the evasive bot (even weights), with the police's PPO settings of fast4 (8,192 decisions an update, λ 0.99) and the default patience (3).

| Shaper | Hypothesis |
|---|---|
| `none` | the baseline: the outcomes alone |
| `pursuit` | today's shaping, the one the leagues train with: a new shaper must do better than it, not only better than none |
| `formation` | how well the whole formation is placed to block Jack's way home or arrest him teaches the police better than pursuit |

The formation shaper pulls as hard as `pursuit`, on average: its two terms are weighted 0.8 and 0.2 (P_block moves about 0.005 a police decision, P_arrest about 0.043, so arresting carries about two thirds of the pull), and its scale, 2.1, matches pursuit's movement (about 0.0132 a decision, against the formula's 0.0063; 100 games of fast4's generation 6 police against Jack's Nash mix). It moves less often (16% of police decisions, against pursuit's 43%), in larger steps: part of what the selection tests.

**`police-networks-1`** (`packages/train/config/selections/police-networks-1.toml`): **which network do the police learn best with, at the same budget and after the same warm-up?** Its shared run names a teacher, so every candidate is warmed up: it copies fast4's police pick (`[police.imitate] teacher`) in its games against fast4's Jack, then trains the shaper selection's run (without its start) from its copy.

| Network | Hypothesis |
|---|---|
| `gnn2x64h64` | the baseline: `arch-3`'s pick, the cheapest that no other beat |
| `gnn2x128h128` | fast4's and fast5's police: twice as wide, heads 128 |
| `gnn3x128h128` | one message-passing layer more sees further across the board, which coordinating officers needs |
