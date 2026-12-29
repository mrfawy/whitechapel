# Runs

A training run is the building block of everything else: one side's network changed by an objective, evaluated against frozen opponents, and saved. A warm-up is one, every league learner's step is one, and every job of a study's queue is a run or a league of them. This is the reference of a run's config and of how a run trains and ends. Where runs sit among the layers is in [architecture](architecture.md#the-layers); why the learning works as it does is in the [learning design](learning-design.md); how a study compares runs is in [the queue](queue.md) and the [research guide](research-guide.md).

## The run config: two layers

A run config has two layers in one file. Each key is a flag of `make train` without its dashes, and a table prefixes its keys (`budget` under `[police.ppo]` is `--police-ppo-budget`); `make train ARGS=--help` lists them all with their defaults. `make train` runs one (`research/whitechapel/train.toml`, or another file's with `ARGS="--config <file>"`; a flag typed after it wins over the file); a study's run job is one too, added to its queue as it is (`queue add <file>`), and run with the study's constraints laid over it ([research guide](research-guide.md#what-the-person-sets)). A run takes the machine's memory as a league's run of the same side and workers does (the [training manual](training-manual.md), section 3).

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
| `run-label` | none | the start of the run's name (`<label>-police-vs-...-<time>`), so two runs started in the same second never collide. In a study's queue it is the job's identity and its folder's name, `training/research/<game>/runs/<label>/` |
| `[rewards]`: `outcome`, `night-outcome` | 1, 0.25 | the whole game's rewards: the outcome, and each night Jack gets home |

**One table per side,** with the same key paths as a league's side, every key without the side's name (the table names it). The run uses the table of the side it trains; the other side's, when there is one, is read and checked, unused.

| Key | Default | What it does |
|---|---|---|
| `[<side>]`: `start` | none | the checkpoint the run starts from (its network shape too); left out, a new network of the side's `[<side>.actor]` and `[<side>.critic]` shape |
| `[<side>.rewards]`: `shaper`, `gamma` | Jack's `home` and 0.99, the police's `pursuit` and 1 | the side's reward shaper by name (learning design, section 3; `none`: no shaping) and its discount. The game maps them onto its own reward settings (`Game.rewardsFor`); a key the side hasn't got, or a shaper it has none of, is refused when the file loads |
| `[<side>.ppo]`: `budget` | 300,000 | a PPO run's budget, in the learner's decisions; 0 evaluates the start network only |
| `[<side>.ppo]`: `eval-every` | 50,000 | decisions between evaluations: the points of the learning curve. Kept as whole rounds of `collect-steps` (PPO learns only after a round's collection), and the budget buys whole spacings: 150,000 at 50,000 with rounds of 8,192 is three spacings of six rounds (147,456 decisions), so a run never trains past its budget by more than part of a round |
| `[<side>.ppo]`: `patience` | 3 | stop once this many evaluations in a row gain nothing beyond noise over the last gain (below); 0: the whole budget. A run config's only: a league's runs train their whole budget |
| `[<side>.ppo]`: `learning-rate`, `gae-lambda`, `clip`, `entropy`, `value-weight`, `max-grad-norm`, `buffer`, `collect-steps`, `repetitions`, `batch-size` | PPO's defaults | PPO's settings (learning design, section 3) |
| `[<side>.imitate]`: `teacher` | none | what an imitate run copies: a policy's name or a checkpoint `.pt` |
| `[<side>.imitate]`: `patience` | 3 | its rounds stop once this many in a row gain nothing beyond noise in their evaluations over the last that did, as a PPO run's evaluations stop it (at least 1). How much a round records is the game's (`Game.warmUp`) |
| `[<side>.auxiliary]`: `passes`, `learning-rate`, `weight`, `clone-weight` | the step's defaults | the auxiliary step, for an actor with auxiliary heads ([auxiliary heads](auxiliary-heads.md)) |
| `[<side>.actor]`, `[<side>.critic]`: `net`, `layers`, `hidden`, `head-width`, `head-layers`, `auxiliary` | gnn, 3 layers, 64 wide; the critic the actor's | a new network's shape (every network family's shape options), when there is no `start` |

**Opponents and their weights.** `training-opponents` and `eval-opponents` are lists of `spec` or `spec:weight`: a bot's name or a checkpoint's path, and its share of the games (normalised: 1 each is an even mix; left out, a weight is 1). Each game's opponent is drawn by weight. A weighted mix:

```toml
training-opponents = [
    "training/leagues/example/runs/league-example-g2-league-exploiter-jack-vs-league-mix-gnn2h128-game-init-20261217-124127/last.pt:0.63",
    "training/leagues/example/runs/league-example-g5-league-exploiter-jack-vs-league-mix-gnn2h128-game-init-20261221-081527/last.pt:0.18",
    "evasive:0.19",
]
```

The league fills exactly this for each of its runs, from its rules: each member of the role's mix (the opponents by PFSP, a main's self-play and verification shares, a main exploiter's target and curriculum) with its weight; the run's record keeps them.

### How a run trains and ends

A run changes one side's network by its **objective**, evaluates it against its eval opponents, and saves `best.pt` (its best evaluation's network) and `last.pt` (the one it ends with). It returns its rates, why it stopped, and every evaluation with each eval opponent's record apart. Its folder is `training/checkpoints/<run>/` by hand, `training/research/<game>/runs/<label>/` as a study's job.

**The evaluation is one, whatever the objective** (`train/run_evaluator.py`): the network is saved as the evaluation's checkpoint (`evaluations/<decisions>.pt`) and plays matches (`train/evaluation_matches.py`, the matches layer) against each eval opponent:

- **exact shares:** each eval opponent plays its share of `eval-games` by weight, in whole games (weights 2 and 1 over 300 games: 200 and 100);
- **seeds from the run's seed:** each opponent's game g on the seed drawn from the run's `seed` and the opponent's place in `eval-opponents`, plus g, so runs of one seed (the jobs a study compares, a warm-up and the run after it) play the same evaluation games, every evaluation of a run the same ones, and the side's `random` bot (the baseline, `eval/random_<metric>_rate`, played once) and an imitation's teacher those too;
- **the run's episode:** each game is the run's `episode` (a run on nights is evaluated on nights);
- **sampled moves,** as the network plays in training, from each game's own random stream (a network seeds its sampling at each game's start from the game's seed), so a game's moves depend only on its seed and its players;
- in `eval-workers` worker processes (left out: the run's `envs`): each opponent's games split into as many runs of consecutive games as there are workers (near-equal, the first ones taking the remainder; fewer runs when it has fewer games), each a match, joined back in game order. The records and traces are the same however many workers play them.

With `telemetry` on, the matches are traced (`traces/eval-<decisions>`, the learner named by its checkpoint).

- **`ppo`** plays the training opponents, collects, learns (masked PPO), round after round, evaluated once before it learns and every `eval-every` decisions, until the budget is spent, its patience runs out or it is stopped (below). The run drives Tianshou's epochs itself, an epoch the decisions between two evaluations; Tianshou evaluates nothing. A budget of 0 only evaluates its start network (comparing leagues' picks: the [how-to](howto.md#compare-leagues-picks)).
- **`imitate`** copies a teacher: round 1 from the teacher's own games against the training opponents (in turn), each later round (DAgger) from the network's own games, which the teacher labels ([imitation learning](imitation-learning.md)). It evaluates its start network and then each round's, and its teacher once on the same games (`eval/teacher_win_rate`). Its rounds stop on patience, as a PPO run does (below), a round's evaluation in place of one every `eval-every` decisions; each round's epochs stop once they gain nothing beyond noise on held-out decisions.

**Patience: a run stops on no progress** (`train/patience.py`), a PPO run before its budget and an imitate run's rounds. Once `patience` evaluations in a row show no gain beyond noise over the reference, the run stops. The reference is the last evaluation that counted as a gain (at first, the start network's), and a gain is a rate above it by more than two standard errors of their difference: about 7 points at 400 games, 8 at 300. A fixed reference lets slow, steady progress add up (40%, 44%, 48%: the 48% gains), and a lucky high evaluation raises no bar. At the default 3 the slowest progress a run keeps is about 2.3 points an evaluation; 0 always trains the whole budget. Why it ended goes to the log, TensorBoard (`stopped`) and the last checkpoint. It stops a run that has **stopped learning**, never one that passed a hurdle: that early stop ended runs still learning ([learning design](learning-design.md#5-the-league), section 5).

**A stop flag ends a run cleanly** (`train/stop_flag.py`): a file `stop` in the run's folder, which `queue cancel <job>` writes for a running job. A PPO run looks for it after each evaluation and ends there ("stopped on request after N decisions"), saving its `last.pt` as at any end; an imitation looks before each round; a league before each generation. The runner removes it once the job has ended.
