# Architecture

How the framework is put together and how a training run flows through it. Read this first; the other docs go deeper ([README](../README.md#documentation) lists them).

## What it is

**THOTH** is a framework for training agents in **two-sided, turn-based games**, and it imports no game: a game is a plug-in, a package of its own that describes the game through a few protocols in `core` and registers it. The trainer (`train`) and the networks (`agents`) then train both sides of it by PPO and imitation and run self-play leagues, and the research loop's tools (`research`) queue runs, measure their agents on a game's benchmark and keep what improves, without knowing which game it is. The main game is **Letters from Whitechapel** (Jack against the police): its engine (`env`), play sessions (`play`), a pygame board (`ui`), a game server (`api`) and a React client (`web`). **Connect Four** (`connectfour`) is PettingZoo's `connect_four_v3` wrapped as a plug-in: a symmetric game, where one player plays both seats, and one that can end in a draw. The **toy games** (`toy`: the toy chase, and a toy tic-tac-toe that is symmetric and can draw) implement the same protocols in full, so the framework's tests never need a real game.

## The packages

A uv workspace, one package per job under `packages/<name>/`, in two kinds of namespace ([guidelines](guidelines.md), "Layout"): the framework's packages in `thoth` (`thoth.core`, `thoth.telemetry`, `thoth.agents`, `thoth.probes`, `thoth.train`, `thoth.research`), and each game's in its own: Whitechapel's in `whitechapel` (`whitechapel.env`, `whitechapel.play`, `whitechapel.ui`, `whitechapel.api`), Connect Four in `connectfour`, the toy games in `toychase`. No framework module imports a game's (`tests/test_framework_imports_no_game.py` checks it).

```
  THOTH, the framework (thoth.*)         Letters from Whitechapel (whitechapel.*)
  ──────────────────────────────         ────────────────────────────────────────
  research ──► train ───► agents ───► core ◄── env ◄── play ◄── api ◄╌╌ web (socket events)
               │          ▲          ▲  ▲     │       ▲
               ├► probes ─┘          │  └─ toy │       ui ──► agents (loads checkpoints), telemetry (records and replays traces)
               │     │               │         │
               └─────┴──► telemetry ─┘ ◄───────┘ (its probes plug into telemetry's framework)
                                ▲    ▲
                                └────┴── connectfour (Connect Four; agents only for its viewer's checkpoints)
```

An arrow points to what a package imports; the table lists every dependency. Each package imports only what its `pyproject.toml` lists.

| Package | Its job | Depends on |
|---|---|---|
| `core` | the protocols the game, the networks and the trainer share; the registries; config options | nothing of ours |
| `env` | Whitechapel: rules engine (a state machine), board, police belief, PettingZoo environment, bots, reward shapers, its own probes (`jack-spot`, `shaper-moves`) | `core`, `telemetry` |
| `agents` | the networks (GNN, GAT, MLP), checkpoints, a checkpoint as a policy | `core` |
| `train` | the trainer, matches, the league, the benchmark (`train/benchmark/`: a game's ruler, an agent measured against its members' mix, promotions and ratings; the `benchmark` command), diagnostics (on probes) | `agents`, `probes`, `telemetry`, `core` |
| `research` | the research loop's tools: a study per game (its constraints), its board of jobs and the runners that take them; the `queue` and `runner` commands | `train`, `agents`, `telemetry`, `core` |
| `telemetry` | games' traces (a row per game and per decision): the recorder around a game's env, the Parquet files, the replay, a side's recorded moves as a policy, the `traces` command ([telemetry](telemetry.md)); the probe framework, without torch: `Probe`, `PROBES`, `ProbeResult`, the `ProbeContext` protocol, the `[probes]` config section | `core` |
| `probes` | the `probe` command and its context (checkpoints made into players), and the probes that know no game: `kinds`, `moved`, `agreement`, `rewards`, `critic` | `agents`, `telemetry`, `core` |
| `toy` | the toy games (`toychase`) for the framework's tests: the toy chase, and a toy tic-tac-toe (symmetric, with draws) | `core` |
| `connectfour` | Connect Four (`connectfour`): PettingZoo's `connect_four_v3` as a symmetric game, its bots (`random`, `greedy`), and a viewer on PettingZoo's own board (`make connect-four`: watch, replay a trace, play a seat) | `core`, `telemetry`; `agents` for checkpoints (its `networks` extra) |
| `play` | play sessions: a game with a seat per side, which every client drives | `env`, `core` |
| `ui` | the pygame board (`make play`, each game it shows recorded as a trace; a traced game played again, `make replay`) | `play`, `env`, `agents`, `telemetry`, `core` |
| `api` | the Flask-SocketIO game server for the web client | `play`, `env` |
| `web` | the React client (npm, not in the uv workspace) | `api`, over sockets |

## The layers

Bottom up. Each layer uses the one below it and adds its own rules.

```
 research loop   a study per game: a board of run and league jobs, runners
 league          its own process: generations of trainer runs, matches, ratings, picks
 benchmark       a game's ruler: its store (versions, matches, measurements), each version's mix, ratings
 trainer         one run: one side, one run config, an objective (ppo or imitate)
 matches         any players against each other, on fixed seeds, in worker processes
 the game        rules, observations, rewards, through core's protocols
```

### 1. The game (`core`)

The trainer sees a game only through these protocols:

| Protocol | File | What it is |
|---|---|---|
| `Game` | `core/game.py` | the game as the trainer sees it: `name`, `version` (how it plays out: a trace replays only at its game's version), `sides`, `symmetric` (whether one player plays both seats: `core/seats.py`), `episodes` (shortest first, the whole game last), `metrics` (`win` first), `env(...)`, `rewardsFor(side, settings)`, `warmUp(side)`, `actionKind(...)` |
| `Side` | `core/side.py` | one side: a `value` (its name) and its `opponent` |
| `Policy` | `core/policy.py` | anything that picks a side's actions: `act(env, rng)`, `topActions(...)`, `reads`. Bots subclass `ScriptedPolicy` (`core/scripted_policy.py`) |
| `TurnBasedEnv` | `core/turn_based_env.py` | the base of every game's PettingZoo AEC environment. It keeps each game's seed (`gameSeed()`: the reset's, or one it draws from its own stream), so a game replays from its seed and moves. It writes the observation from the game's own representations (`{observation, action_mask}`, keys in `core/observation_keys.py`), the rewards (the outcome, 0 to both after a draw, the game's event rewards, potential-based shaping that sums to zero over each stretch of play) and `EpisodeEnd` in the info at the end (its `winner` None for a draw). A game writes only its rules, and each side's view (`sideView`) |
| `RewardSettings` | `core/reward_settings.py` | a game's reward weights and discounts, made by `Game.rewardsFor` from a run config's `[rewards]` and `[<side>.rewards]` keys; `OutcomeRewards` (`core/outcome_rewards.py`) is the one for a game rewarded by its outcome alone (Connect Four's, tic-tac-toe's) |
| `ActorRepresentation` | `core/actor_representation.py` | what a side's actor sees and how its choices are numbered: from the side's view alone, its observation and its choices onto the game's legal actions, and the game's optional parts it `reads`; `GraphActorRepresentation` adds its graph ([representations](representation.md)) |
| `CriticRepresentation` | `core/critic_representation.py` | what a side's critic reads, in training only: from the game's environment and the actor's observation, the actor's parts it keeps and its own; `GraphCriticRepresentation` adds its graph, with the privileged fields and the auxiliary targets |
| `RepresentedSide` | `core/represented_side.py` | a side through the representations a player names: the one place a game becomes a network's observation and a network's choice the game's action (the trainer's env, the warm-up's recordings, a trained player, the probes) |
| `GraphSpec` | `core/graph_spec.py` | a side's observation as a graph, for graph networks: node types, relations, per-node action heads, privileged fields (critic only), auxiliary targets |

**How a game plugs in.** A package names a module in one of the framework's entry-point groups (`thoth.*`) in its `pyproject.toml`. Importing that module registers its classes with a registry, found through `Registry` (`core/registry.py`). Each registry imports its group's modules at its first lookup, once. Commands then name things by string: `game = "whitechapel"`, `opponent = "heuristic"`, `shaper = "pursuit"`.

| Registry | Group | Registers | Lookup |
|---|---|---|---|
| `GAMES` (`core/game_registry.py`) | `thoth.games` | `@GAMES.register` on a `Game` class | `GAMES.load(name)` |
| `POLICIES` (`core/policy_registry.py`) | `thoth.policies` | `@POLICIES.register(side, name)` on a bot | `POLICIES.make(side, name)` |
| `ORACLES` (`core/oracle_registry.py`) | `thoth.oracles` | `@ORACLES.register(side, name)` on a seat's perfect player, one a seat | `ORACLES.oracle(side)`, by the oracle command alone |
| `NETWORKS` (`agents/networks/network_registry.py`) | `thoth.networks` | `@NETWORKS.register(name)` on a `NetworkFamily` | `NETWORKS.family(name)` |
| `SHAPERS` (`env/rl/shaping/shaper_registry.py`), Whitechapel's own, not the framework's | `whitechapel.shapers` | `@SHAPERS.register(side, name)` on a `Shaper` | through `Game.rewardsFor` |
| `PROBES` (`telemetry/probe_registry.py`) | `thoth.probes` | `@PROBES.register(name)` on a `Probe` | `PROBES.probe(name)` |
| `ACTOR_REPRESENTATIONS`, `CRITIC_REPRESENTATIONS` (`core/representation_registry.py`) | `thoth.actor_representations`, `thoth.critic_representations` | `@ACTOR_REPRESENTATIONS.register(side, name)` on a representation (each game's own is `default`) | `RepresentedSide(side, RepresentationNames(actor, critic))` |

Today: `env` registers the game `whitechapel`, its bots (Jack: `random`, `shortest_path`, `wander`, `evasive`; police: `random`, `heuristic`, `cheater`), its shapers (Jack: `home`, `none`; police: `pursuit`, `formation`, `none`) and its probes (`jack-spot`, `shaper-moves`). `toy` registers `toy` and `tictactoe`, their bots and their oracles (the chase's chaser `stand-in`, its runner none; tic-tac-toe's `minimax`). `connectfour` registers `connect_four`, its bots (`random`, `greedy`) and its oracle (`solver`). `agents` registers `mlp`, `gnn`, `gat`. `probes` registers `kinds`, `moved`, `agreement`, `rewards`, `critic`. Each game registers its own representations, `default` for each side, and the toy chase's runner a second, `moves`.

### 2. Matches (`train/matches/`)

Games between two policies on fixed seeds, one `MatchJob` each (its games are one of the game's episodes: the whole game unless the job names another), played in worker processes (`train/workers.py`), each a `PlayedMatch`: its games counted as a `Tally` and, for a job marked `traced`, its games as a trace (the worker wraps its env in telemetry's `Recorder`; the players are the job's specs, checkpoints relative to the root). Every evaluated game is played this way: the league's matches and every training run's evaluations, PPO and imitate alike (`train/evaluation_matches.py`), traced when their telemetry is on; the recorder wraps an env nowhere else in the trainer. What plays them is a `MatchPlayer` (`train/matches/match_player.py`: `matches.playJobs`, or a stand-in in tests), which the league and a `TrainRequest` carry. Policies come from specs: a bot's name or a checkpoint `.pt` (`agents.makePolicy`).

### 3. The trainer (`train/train.py`)

**One run, one side, one objective.** `train.run(TrainRequest) -> TrainResult` is the only way anything trains. A `TrainRequest` holds the game, the run's `TrainConfig` (`train/train_config.py`), where its checkpoints go (its run's folder itself, for a study's job named by its label) and what plays its evaluation matches.

| Objective | Module | What it does |
|---|---|---|
| `ppo` | `train/ppo_run.py` | masked PPO (Tianshou) against frozen training opponents, one drawn per game by weight. The run drives Tianshou's epochs itself (`Trainer.reset`, then `execute_epoch` for each spacing of `eval-every` decisions; Tianshou has no test collector): evaluated before it learns and after every epoch, until the budget is spent, patience runs out or its stop flag is raised (`train/stop_flag.py`) |
| `imitate` | `train/imitation/imitate.py` | copies a teacher: round 1 from the teacher's games, later rounds (DAgger) from its own games labelled by the teacher. Evaluated after each round. [Imitation learning](imitation-learning.md) |

- **Evaluations** (`train/run_evaluator.py`, the same for both objectives): each one saves the network as `evaluations/<decisions>.pt` and plays it in `eval-games` games against the eval opponents (`train/evaluation_matches.py`): each opponent its exact share by weight, its game g on the seed drawn from the run's seed and the opponent's place plus g (runs of one seed play the same games), each game the run's episode, moves sampled as in training from the game's own stream (`TrainedPolicy` seeds its sampling at each game's start), each opponent's games split into near-equal runs of consecutive games, a match each, over the `eval-workers` worker processes and joined back in game order: the same records and traces however many workers play them. The side's `random` bot plays the same games once, the baseline. The log (`train/evaluation_log.py`) records the total rate and each opponent's apart. In a symmetric game the player takes either seat: each opponent's games are shared between the seats (the first seat's first), counted as the run's side counts them (`Tally.seenFrom`), and each seat's rate is logged too.
- **Patience** (`train/patience.py`): a PPO run stops once `patience` evaluations in a row show no gain beyond noise over the last gain. "Beyond noise" means two standard errors, everywhere (`train/estimate.py`).
- **Checkpoints** (`agents/checkpoint.py`, the only reader and writer of `.pt` files): `best.pt` (the best evaluation), `last.pt` (the end) and `evaluations/<decisions>.pt` (each evaluation's network; an imitate run's decisions are those it learned from). Each holds the actor, the critic, their shapes and the run's record, which holds every evaluation so far (`runEvaluations`, `train/run_outputs.py`).
- **Telemetry** (`telemetry` in the run config, on by default): an evaluation's matches are traced jobs, whose recorder keeps each game's seed, episode, players, winner and moves; the run's evaluator (`train/run_evaluator.py`) writes them as `traces/eval-<decisions>.games.parquet` and `.decisions.parquet`, the learner named by the evaluation's checkpoint, whatever the objective; an imitate run's teacher's games as `traces/teacher`. Off, nothing is wrapped or written ([telemetry](telemetry.md)).
- **Auxiliary heads:** when the actor has them, PPO becomes `PPOWithAuxiliary` (`train/ppo_with_auxiliary.py`), which adds a supervised step after each update ([Auxiliary heads](auxiliary-heads.md)).

The league takes the trainer as a parameter typed by the `Trainer` protocol (`train/trainer.py`): `train.run` by default, a fake in tests. Independent runs train side by side in worker processes (`train/parallel_runs.py`). A run's config is referenced in [runs](runs.md).

### 4. The benchmark (`train/benchmark/`)

A game's ruler: its config (`research/<game>/benchmark.toml`, `Benchmark`, never changed: each population's anchors, the games of a match, the seed and the episode) and its store (`training/benchmarks/<game>/benchmark.sqlite`, `BenchmarkStore`: its versions, 0 the anchors and one more with each promotion, every match it played and every measurement). `ActiveMix` is the latest version's members and its mix, a softmax of its members' ratings, and each population's best member (the one of the highest worst match), solved once every pair of rival members has a match and fixed from then on. `BenchmarkRuler` plays a version's missing matches and solves its mix, and measures an agent against the rival's mix as a run's evaluation is played (`EvaluationMatches`, the mix's members by weight: no second evaluation), once per version (`BenchmarkScore`: per member, its win rate against the mix with its noise and the bar it beats the mix past). `Promoter` adds the candidates that beat the mix in a new version. `Ratings` fits every agent of the table a Bradley-Terry rating on Elo's scale, for the report. The `benchmark` command (`train/benchmark/__main__.py`) measures, proposes, promotes and rates; it knows no study. [The benchmark](benchmark.md).

### 5. The league (`train/league/`)

The long run: its own process with its own rules, built from trainer runs. Each side starts from the base its config names (`LeagueSide.base`: a checkpoint, or `new`, a new network of the side's shape), copied or made once into the league's `base/` when it starts (`Population.addBases`); whether a side starts from a warm-up is decided by whoever names its base, a warm-up being an imitate run like any other. Then, each generation until it stalls (`train/league/progress.py`: `stalling`, the verdict of its report; or for a set `generations`): every side's main, main exploiter and league exploiter train one PPO run each, its role's whole budget (a league side has no patience), against mixes the league fills. A run's last evaluation becomes its snapshot's matches in the table (`RunMatch`, kept with the run until the snapshot joins), so the table fills with the games training plays, as AlphaStar's does, and the league plays only its pools' first matches, its mains' games against their fixed pool, the main exploiters' probes and the benchmarks'. No player ever leaves, every player is rated from all the games (`train/league/league_ratings.py`, on the benchmark's rating: `train/rating_fit.py`), and each side's deployment pick, its main hardest to beat, is updated. A symmetric game's league has one population (`core/seats.py`: `populations`, `rivalOf`): its three learners train against it, from both seats (a run's games against an opponent are shared between them, each seat's kept as its own match: `SeatGames`), and its table is the population against itself. Its state is an sqlite registry (SQLAlchemy ORM, `train/league/models/`). It takes its trainer, match player and policy maker through `LeagueWorkers`. The design is the [learning design](learning-design.md#5-the-league), section 5; operating one is the [training manual](training-manual.md).

### 6. The research loop (`research`)

One study per game (`Study`): its constraints (`research/<game>/`, `Constraints`: one file per kind of job, a partial run or league config that always wins, a value that grows with the study's level written as a `Growth`), its level (a number it is given: `Study.open` gives it its benchmark's version, so the constraints know a level and never the benchmark), its folder `training/research/<game>/`, and its board in one sqlite file through the SQLAlchemy ORM (`research/models/`, `JobQueue`). A job is a run or league config as written; what each kind does is a table (`research/job_types.py`). A `Runner` returns to waiting the jobs of a runner that is gone, claims jobs atomically in the board's order, runs each in a process of its own, and records it done or failed. The job's process lays the constraints of its kind over its config as it starts and checks it (the job records the config it runs with), with the code as it is then, so a plug-in added while a runner runs is known to the jobs it starts; then it runs it (`train.run` for a run, the league's `runGenerations` for a league). Measuring its agents is the benchmark's, a tool of its own; the research agent's thinking, what to make of results and what to try next, is the only part left to an agent. [The queue](queue.md), [the research guide](research-guide.md).

## A run, end to end

`make train` (or `make train ARGS="--config <file>"`):

1. **Command.** `python -m thoth.train.train --config research/whitechapel/train.toml`. The TOML's keys are the command's flags without dashes (`core/config_arguments.py`), and a flag typed after the file wins.
2. **Game.** The `game` key finds the game: `GAMES.load("whitechapel")`.
3. **Options.** `TrainConfig`'s fields are declared once with `option(default, help)` (`core/option.py`). `addOptions` and `optionsOf` (`core/config_options.py`) turn them into flags and read them back. Each side's table (`[<side>]`, `.rewards`, `.ppo`, `.imitate`, `.auxiliary`, `.actor`, `.critic`) is read the same way under the side's prefix (`train/run_side_options.py`).
4. **Config.** `configOf` builds a frozen `TrainConfig`. It is checked at load: a shaper the side hasn't got, or an imitate run without a teacher, is refused before anything runs.
5. **Objective.** `train.run` dispatches on `objective`. For `ppo`: build the learner (from `start` or a new `NetworkSpec`) on its training environments (`train/envs.py`; in each, a `SingleAgentEnv` lets the frozen opponent play inside `step()`), play the random bot on the evaluation games as the baseline, evaluate the start network, then train one epoch of `eval-every` decisions and evaluate, again and again, until the budget is spent or patience runs out.
6. **Outputs.** It saves `best.pt`, `last.pt` and each evaluation's checkpoint (with telemetry on, each evaluation's traces too), writes the curves to TensorBoard and returns a `TrainResult`: run name, checkpoints, rates, every evaluation per opponent, minutes, why it stopped.

A run's name (`train/run_name.py`, e.g. `police-vs-heuristic-gnn2h128-game-init-<time>`, after its `run-label`) is both its TensorBoard folder and its checkpoint folder.

## Plug-in points

| You add | Where | How it registers |
|---|---|---|
| a game | a package with a `Game` class, a `TurnBasedEnv` subclass (its own rules, or an existing PettingZoo game adapted: `connectfour/connect_four_env.py`), a `Side` enum | `@GAMES.register`, module in `thoth.games` |
| a bot | a `ScriptedPolicy` subclass in the game's package (Whitechapel: `env/rl/policies/<side>/`) | `@POLICIES.register(side, name)`, module in `thoth.policies` |
| an oracle | a seat's perfect player, a `ScriptedPolicy` subclass in the game's package (`connectfour/solver_oracle.py`); it only measures (`make oracle`), never trains | `@ORACLES.register(side, name)`, module in `thoth.oracles` |
| a shaper (Whitechapel) | a `Shaper` subclass in `env/rl/shaping/`, made of `terms.py` | `@SHAPERS.register(side, name)`, imported by `env/rl/shaping/__init__.py` |
| a network kind | a `NetworkFamily`, its shape dataclass and modules (`agents/networks/`) | `@NETWORKS.register(name)`, module in `thoth.networks` |
| a probe | a `Probe` subclass with its options and its `ProbeResult` subclass: a game-agnostic one in `probes/`, a game's own in its package (Whitechapel: `env/rl/probes/`) | `@PROBES.register(name)`, module in `thoth.probes` |
| a representation | an actor's representation (its observation and choices, from the side's view; a graph's too for graph networks) or a critic's (its input, from the engine), in the game's package (Whitechapel: `env/rl/representations/`) | `@ACTOR_REPRESENTATIONS.register(side, name)` or `@CRITIC_REPRESENTATIONS.register(side, name)`, module in `thoth.actor_representations` or `thoth.critic_representations`; a run names it in `[<side>.actor]` or `[<side>.critic] representation` |
| an auxiliary head | an `AuxiliaryTarget` in the side's critic graph's `auxiliary`, its truth one of the graph's privileged fields (Whitechapel: `env/rl/graph.py`, the police's critic) | none: `[<side>.actor] auxiliary = true` turns the heads on |

Recipes for each are in the [how-to](howto.md).

## Outputs and telemetry

Everything a command writes goes under `training/` in the working directory (`train/paths.py`).

| Layer | Folder | What is there |
|---|---|---|
| run by hand | `training/checkpoints/<run>/` | `best.pt`, `last.pt`, `evaluations/<decisions>.pt` (its evaluations' networks), `traces/eval-<decisions>.games.parquet` and `.decisions.parquet` (their games, with telemetry on; an imitate run's teacher's, `traces/teacher.*`), `traces/probes/<probe>/eval-<decisions>.json` (a probe's result on a trace, when one is run: `make probe`, the league's diagnostics); log `training/logs/train.log` |
| every run | `training/logs/tb/<run>/` | its TensorBoard curves (below) |
| study | `training/research/<game>/` | `queue.sqlite` (its jobs and its log), `runs/<label>/` (each run job's folder, as a run's above, and `job.log`), `leagues/<label>/` (each league job's, as a league's below), `runner.log` |
| benchmark | `training/benchmarks/<game>/` | `benchmark.sqlite`: its versions, every match it played, every measurement |
| league | `training/leagues/<name>/` | `league.sqlite` (registry), `league.toml` (its config), `league.log`, `base/` (each side's base, `<side>.pt`), `imports/`, `runs/` (each run's folder, as above), `traces/matches-<generation>.*` (its matches, with telemetry on; the bootstrap's `matches-0`), `report/` (`summary.txt`, plots, `runs.txt`), `deploy/` (`<side>.pt`, `pick.txt`) |
| the board | `training/play/traces/` | `<YYYYMMDD-HHMMSS>.games.parquet` and `.decisions.parquet`: each game played or watched in the pygame client, one trace per game (unless `--no-record`) |
| league curves | `training/logs/tb/league-<name>/` | the league's TensorBoard curves |

**TensorBoard tags.**

| Family | Written by | Tags |
|---|---|---|
| evaluations | every run (`train/evaluation_log.py`, `train/run_outputs.py`) | `eval/<metric>_rate` (all eval games, e.g. `eval/win_rate`), `eval/<label>/<metric>_rate` (one opponent), `eval/seat/<seat>/<metric>_rate` (a symmetric game's: the games from one seat), `eval/random_<metric>_rate`, `eval/teacher_<metric>_rate` (imitation) |
| text | every run | `config` (the run's whole config), `stopped` (why it ended) |
| PPO | Tianshou | `train/...`, `training/...`, `update/...` (losses, entropy) |
| auxiliary | `train/auxiliary_training_stats.py` | `update/auxiliary/<target>/loss`, `update/auxiliary/<target>/one_of_n`, `update/auxiliary/kl` |
| league | `train/league/league_curves.py` | `league/...`, `strength/<side>_main`, `main/<side>_rating`, `main/<side>_worst_case`, `train/<side>_<role>_rate`, `bots/...`, `yardstick/...`, `exploit/...`, images `progress/<plot>` |

**Records a tool can read** (no TensorBoard needed):
- **A run:** the `TrainResult` that `train.run` returns, and the meta of `last.pt` (run, decisions, rate, metric, opponent, start, the whole config, every evaluation so far, and for PPO why it stopped; each `evaluations/<decisions>.pt` has the same, but why it stopped), read through `agents/checkpoint.py`; its evaluation traces, read with `telemetry/trace_files.py` (`readTrace`) and replayed with `telemetry/replay.py`; the probes' results beside them, read with `telemetry/result_files.py` (`readResult`), whose `numbers()` any reader can list or plot.
- **A study:** `queue.sqlite` (its jobs; `research/models/`).
- **A benchmark:** `benchmark.sqlite` (`train/benchmark/models/`: its versions, the members each added and its mixes; its matches; its measurements).
- **A league:** `league.sqlite` (players, matches, benchmarks, generations, runs and verdicts; `train/league/models/`), `report/summary.txt`, `deploy/pick.txt`, its matches' traces (`traces/`).

### Where telemetry and probes attach

**Traces** ([telemetry](telemetry.md)): the same minimal rows (a game's seed, episode, players and winner; each decision's side and action), the same recorder (`telemetry/recorder.py`) or the same rows, the same two Parquet files, for every game that is evaluated or shown:

| Games | Traced by | Written to |
|---|---|---|
| a run's evaluations, PPO or imitate, and an imitate run's teacher's | traced `MatchJob`s (`train/evaluation_matches.py`), `train/run_evaluator.py` | `<run>/traces/eval-<decisions>`, `<run>/traces/teacher` |
| a league's matches | traced `MatchJob`s, `train/league/match_traces.py` (written after every match) | `training/leagues/<name>/traces/matches-<generation>` |
| the games on the board | `ui/client/play_recorder.py`, from the session's decisions (`Session.decisions`: TurnView's action ids) | `training/play/traces/<YYYYMMDD-HHMMSS>` |

Each switch is a `telemetry` key: a run's (`TrainConfig`, on by default; a study's runs take it from their config), a league's (`LeagueConfig`, its default TrainConfig's), which covers both its runs' evaluations and its matches, and the client's `--no-record`. Training games are not traced.

**Probes** (`make probe`, [telemetry](telemetry.md#probes)): questions over traced games, apart from training: nothing in a run, a study's runner or a league's generations runs them. The framework is `telemetry`'s (no torch): `Probe`, `PROBES`, `ProbeResult`, the `ProbeContext` protocol (the trace, the game, the replay, `player(side, spec)`), the `[probes]` config section, the result files beside a trace (`telemetry/result_files.py`). `probes` holds the command, its context (`agents.makePolicy` for players), `TraceAnswers` (probes on one trace, their results kept) and the game-agnostic probes; a game's own probes are in its package (Whitechapel's `jack-spot` and `shaper-moves`, `env/rl/probes/`), asking networks only through `Policy` (`auxiliary(env)` for a network's auxiliary heads). [How to add one](howto.md#add-a-probe).

**The league's run diagnostics** (`train/league/diagnostics.py`, `make league-diagnostics`): for every finished league run, the probes `moved`, `critic`, `rewards` and `kinds` on its last evaluation's trace (their results kept beside it, so a run is probed once), and its `TrainingCurves` (`train/diagnostics/training_curves.py`: entropy, critic loss and training returns from TensorBoard, which only training writes them to; the first and last evaluation from the run's own record); the table is `report/runs.txt`. [Reading a league](diagnostics.md).

**The seams a telemetry or probing layer would use:**
- **The `Trainer` protocol:** every run goes through `train.run`, and the league (`LeagueWorkers.trainer`) takes it as a parameter, so a wrapper passed there sees each `TrainRequest` and its `TrainResult`.
- **`ScalarWriter`** (`train/scalar_writer.py`), the protocol evaluations write their rates through; and the run's TensorBoard folder, named after the run.
- **The checkpoints:** `best.pt`, `last.pt` and each evaluation's of every run, with their meta (the run's evaluations among it).
- **The traces** above, replayed position by position (`telemetry/replay.py`); and the `MatchPlayer` protocol (`train/matches/match_player.py`), through which the league's matches pass with their traces.
- **The records above:** a study's database and the league's registry, each written as a step finishes, so a reader can follow a job in progress.
- **`Game.actionKind`** and `GraphSpec.auxiliary`: the game-side facts a probe can ask for without knowing the game.

## Using the packages in another project

The packages install on their own from this repository (uv's `git` sources with a `subdirectory`, e.g. `packages/env`); a package needs the workspace packages it depends on (`thoth-*`, `whitechapel-*`), from the same commit:
- **the game alone:** `whitechapel-env` with `thoth-core` and `thoth-telemetry` (the probe framework its own probes plug into), no torch. `whitechapel.env.rl.env.WhitechapelEnv` is a PettingZoo AEC environment ([`packages/env/README.md`](../packages/env/README.md)).
- **the trainer on another game:** `thoth-train` trains any game that implements `thoth.core.game.Game` and registers it under the `thoth.games` entry points; a run config names it by that name (`game = "<name>"`). [How-to](howto.md#add-a-game).
- **the trained players:** `thoth-agents` loads a checkpoint as a policy of its game ([`packages/agents/README.md`](../packages/agents/README.md)).
- **games' traces:** `thoth-telemetry` with `thoth-core`, no torch: reads a run's evaluation traces and replays their games, and holds the probe framework ([`packages/telemetry/README.md`](../packages/telemetry/README.md)).
- **probes over traces:** `thoth-probes` with `thoth-agents`, `thoth-telemetry` and `thoth-core`: the `probe` command and the probes that ask networks ([`packages/probes/README.md`](../packages/probes/README.md)).

`make test-env` tests core, the games and telemetry the way another project gets them: alone, without torch, with the newest dependencies they allow (CI runs it on Python 3.11 to 3.13).
