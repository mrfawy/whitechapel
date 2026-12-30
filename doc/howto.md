# How-to

Short recipes. Run every command from the repository's root, and use `make help` to list every task. How the pieces fit is in [architecture](architecture.md).

## Set up

1. Install [uv](https://docs.astral.sh/uv/) (and npm for the web client).
2. Run `make setup`: every Python package with CPU torch, and the React client's dependencies. For Python only, run `make sync`.
3. Copy `.env.example` to `.env` if this machine differs from the defaults (the training machine's ssh host, TensorBoard's port).
4. Check: `make test-fast` while working, then `make lint` and `make test` before pushing. Run `make test-env` when you change `core` or `env`. The rules are in [guidelines](guidelines.md).

## Play a game

- **The pygame board:** run `make play`. It reads `packages/ui/config/play.toml`: `mode = "watch"` (two policies play), `"police"` or `"jack"` (you play that side at a physical board and get suggestions). `jack` and `police` take a bot's name or a checkpoint `.pt`. For one game only: `make play ARGS="--jack training/leagues/fast4/deploy/jack.pt"`.
- **A traced game, played again:** `make replay TRACE=<trace> GAME_NUMBER=<n>` ([below](#see-whats-in-a-trace-and-watch-a-game)).
- **The web client:** run `make run-server` and `make run-client` (port 3000), or `make docker-up` for both at once.
- **Connect Four:** `make connect-four` watches two players on PettingZoo's board; `ARGS="--replay <trace> --game <n>"` replays a traced game, and `ARGS="--play red --yellow <spec>"` lets you play a seat ([its README](../packages/connectfour/README.md)).

## Train one run

1. Edit a game's run config, `research/<game>/train.toml` (Whitechapel's, Connect Four's), or write another file with the same keys.
2. Run `make train GAME=<game>`, or `make train CONFIG=<file>`. A flag typed in `ARGS` wins over the file, and `ARGS=--help` lists every key with its default.

A run config has two layers. The top says what the run is: `game`, `side`, `objective` (`ppo` or `imitate`), `training-opponents`, `eval-opponents`, `eval-games`. Then comes one table per side: `[<side>] start`, `[<side>.rewards]`, `[<side>.ppo]` (budget, `eval-every`, `patience`), `[<side>.imitate]`, `[<side>.actor]`. The reference is [runs](runs.md#the-run-config-two-layers).

```toml
game = "whitechapel"
side = "police"
episode = "game"
training-opponents = ["evasive:2", "training/leagues/fast4/deploy/jack.pt:1"]
eval-games = 300

[police.ppo]
budget = 150_000
eval-every = 50_000
```

The checkpoints go to `training/checkpoints/<run>/`, the curves to `training/logs/tb/<run>/` and the log to `training/logs/train.log`.

**A warm-up** is an imitate run: `make train CONFIG=research/whitechapel/warm-up.toml` copies the cheater into a new police network. Its `last.pt` can be a league side's `base` ([training manual](training-manual.md#making-a-base-with-a-warm-up)).

## Start a study

One study per game: its constraints fix what every run and league must have, a board holds its jobs, a runner takes them and keeps what improves on the game's benchmark ([research guide](research-guide.md), [the queue](queue.md), [the benchmark](benchmark.md)).

1. **Its benchmark:** `research/<game>/benchmark.toml`, each population's anchors (`[anchors]`, a list per side of its own agents: bots by name, checkpoints by path), `games` a match, `seed` (left out: 0). Never changed once written; its store, `training/benchmarks/<game>/benchmark.sqlite`, is the benchmark's own. Whitechapel's and Connect Four's are there.
2. **Its constraints:** `research/<game>/`: `train_constraints.toml`, any keys of a run config, which always win over a run job's (usually every run's length: `[<side>.ppo] budget`, `patience`, `eval-every`, and `eval-games`); and `league_constraints.toml`, any keys of a league config, over a league job's (usually each population's run budgets, `main-budget` and `exploiter-budget`: a league runs until it stalls, so they set what a generation costs). Left out, a key is the job's own; an empty file fixes nothing. A whole-number key may grow with the study's level, its benchmark's version: `budget = { start = 500_000, growth = 1.5, cap = 2_000_000 }` is its start at version 0, times its growth with each promotion, never past its cap, as each job starts. Whitechapel's and Connect Four's are there.
3. **Add runs:** a run config each (as for `make train`), with a `run-label`, kept in `research/<game>/jobs/<label>.toml` (committed with the code it uses, so the job's recorded commit has both):

   ```
   make queue ARGS="--game connect_four add research/connect_four/jobs/c4-mlp.toml --description 'the baseline'"
   ```

   Jobs go to the end of the board; `next <job>` moves a waiting one to the front, `cancel <job>` removes a waiting one or stops a running one cleanly. A run that starts from another job's agent (`start = "training/research/<game>/runs/<label>/last.pt"`) waits for that job. `make queue ARGS="--game <game> list"` shows every job.
4. **Run a runner:** `make runner ARGS="--game <game>"` (`--parallel 2` for two jobs at a time). It takes each job as soon as a slot is free, and ends once no job can start (`--wait <minutes>`: once none could for that long); started again, it returns to waiting the jobs a runner of this machine that is gone left running. On the training machine: `make remote-queue ARGS="..."` to add jobs there, `make remote-runner ARGS="--game <game>"` to start one in tmux, `make remote-pull` to copy `training/research/` and `training/benchmarks/` back.
5. **Read the results:** `make queue ARGS="--game <game> show <job>"` for one job (its evaluations, its agents, its config as it ran), then `make benchmark ARGS="--game <game> <agent> <other>"` to measure its agents beside the best so far: a difference counts beyond their combined noise. `make study-report ARGS="--game <game>"` shows the whole study: every job's agents with their ratings and scores, the best so far, the promotions, and a plot of the ratings over time (`training/research/<game>/report/`).

A league job's picks are its agents, measured like any. Promoting them, or any agents, is the benchmark's own command, run when the caller decides: `make benchmark ARGS="--game <game> propose <agent>..."` shows who beats the mix, `promote` makes them members in a new version of the benchmark; `make benchmark ARGS="--game <game> ratings"` rates every agent the benchmark has played.

**Comparing a setting** is a group of run jobs that differ in it alone (one seed, related labels: `police-shapers-none`, `police-shapers-pursuit`), added together, each measured on the benchmark.

## Start a study with a research agent

A research agent runs a study on its own: a coding agent (Claude Code, for one) that forms hypotheses, writes plug-ins (a representation, a network, a bot, a shaper), queues runs and leagues, measures their agents and keeps what plays better. Its program, tools and limits are in [the research guide](research-guide.md). To start one on a game (here Connect Four):

1. **A checkout for it on the machine that trains**, on a branch of its own (while it works there, other work happens in another clone or a git worktree):
   ```bash
   git clone <this repository> thoth-research && cd thoth-research
   make setup
   git checkout -b research
   ```
2. **What you set, and it never changes:** the study's constraints, every run's and league's budget, which may grow with each promotion of the benchmark (`research/connect_four/train_constraints.toml`, `league_constraints.toml`), and the benchmark, the ruler every agent is measured on (`research/connect_four/benchmark.toml`). With Claude Code, the agent's own settings, `.claude/research-agent.json`, deny it edits to them and pushes to `research`, `dev` and `main`; they apply to its session alone, so you and other sessions in the checkout still can.
3. **Start the agent in the checkout**, in a tmux session so it keeps going when you log out, in a mode that doesn't stop to ask for permissions, and give it the brief through `/loop`, nothing more:
   ```bash
   tmux new -s research-agent
   claude --permission-mode auto --settings .claude/research-agent.json
   ```
   ```
   /loop You are the research agent for connect_four: read doc/research-guide.md and follow it.
   ```
   A session alone stops at the end of its turn and waits for someone to type; `/loop` with no interval has the agent schedule its own next turn, timed to its jobs, so it carries on for days. It reads the guide, starts its runner (in a tmux session named `runner`), runs a baseline, and goes on from there. Started again later the same way (`claude --continue --permission-mode auto --settings .claude/research-agent.json`, then the same `/loop` line), it picks up from its scratchboard, `research/connect_four/notes.md`, which it commits on `research` as it goes.
4. **Follow it:** `make study-report ARGS="--game connect_four"` writes its progress to `training/research/connect_four/report/`: every job with its type and its agents' ratings and scores, the best agent (the benchmark's best member, the hardest to beat), its network and how it was trained a step a job from the baseline, the promotions, each job's config, and a plot of the ratings by job, with the latest version's mix below ([how to read it](benchmark.md)). `make queue ARGS="--game connect_four list"` shows what runs and waits; its commits on `research` are its plug-ins, job configs and notes; `tmux attach -t research-agent` shows it at work.
5. **Stop it:** end its session (`tmux kill-session -t research-agent`), stop each job still running cleanly (`make queue ARGS="--game connect_four cancel <job>"`: it ends done, with what it produced), and once none runs, the runner (`tmux kill-session -t runner`).

## Compare leagues' picks

Write a run config with a budget of 0. It evaluates one checkpoint and trains nothing:

```toml
game = "whitechapel"
side = "jack"
episode = "game"
eval-opponents = ["training/leagues/fast3/deploy/police.pt", "training/leagues/fast4/deploy/police.pt"]
eval-games = 400

[jack]
start = "training/leagues/fast4/deploy/jack.pt"

[jack.ppo]
budget = 0
```

Run `make train CONFIG=<file>` and read `eval/<label>/win_rate` in TensorBoard or the log. Compare leagues only at equal experience ([training manual](training-manual.md#7-taking-the-result), section 7).

## Run a league

A game's league is described by `research/<game>/league.toml` (Whitechapel's: `research/whitechapel/league.toml`), and every command below names its game, `GAME=<game>`, or another file, `CONFIG=<file>`. A new `name` starts a new league, and the same name resumes it. Every side names its `base`: a checkpoint (an earlier league's pick, a warm-up's `last.pt`) or `"new"`, a new network of its `[<side>.actor]` shape.

| Where | Command |
|---|---|
| here | `make league` (the generations, from each side's base); `make league-tmux`, `make league-stop` |
| the training machine, once | `make remote-push` (the code; never while a league runs there), `make remote-setup` |
| the training machine | `make remote-league` (start or resume, in tmux), `make remote-stop` |
| checking it | `make remote-status` (standings), `make remote-report` (plots and verdict), `make tunnel` (TensorBoard) |
| taking the result | `make remote-best` (each side's pick to `training/leagues/<name>/deploy/`), `make remote-pull` (everything) |

Add `ARGS="--name <league>"` to act on another league than the file's. Setup, memory limits and pitfalls are in the [training manual](training-manual.md).

## Read results

- **TensorBoard:** `make tensorboard` (http://localhost:6006), or `make tunnel` for the training machine's. A run's `eval/win_rate` is its total rate, `eval/<opponent>/win_rate` each opponent's, and the `stopped` text says why it ended. To see related runs side by side, filter the runs by their labels. All tags are in [architecture](architecture.md#outputs-and-telemetry).
- **A study:** `make study-report ARGS="--game <game>"` (every job's agents with their benchmark scores, the best so far, a plot) and `make queue ARGS="--game <game> list"`, as [the queue](queue.md#what-a-result-holds) explains.
- **A league:** `make league-status GAME=<game>` (standings), `make league-report` (`report/summary.txt` and plots: still learning or stalling), `make league-diagnostics` (`report/runs.txt`: why runs don't learn). How to read them: [training manual](training-manual.md#6-checking-progress), section 6, and [Reading a league](diagnostics.md).

## See what's in a trace and watch a game

A run with telemetry on (the default), PPO or imitate, traces every evaluation's games: `training/checkpoints/<run>/traces/eval-<decisions>.games.parquet` and `.decisions.parquet` (an imitate run's teacher's too, `traces/teacher`). A league traces its matches (`training/leagues/<name>/traces/matches-<generation>`), and the pygame client every game it shows to its end (`training/play/traces/<YYYYMMDD-HHMMSS>`; `make play ARGS=--no-record` doesn't) ([telemetry](telemetry.md)).

1. **The traces of a folder:** `make traces TRACE=training/checkpoints` prints a line per trace below it: its path, game and version, games, decisions and each side's wins.
2. **A trace's games:** `make traces TRACE=training/checkpoints/<run>/traces/eval-49152` (the base path, or either of its files) prints who played it and a line per game: its number, seed, episode, each side's player, winner and decisions. `ARGS="--winner police"` or `ARGS="--player heuristic"` keeps some of them.
3. **A game's moves:** add `GAME_NUMBER=<n>` for its row and every decision (step, side, action), and the command that opens it on the board.
4. **Watch it:** `make replay TRACE=<trace> GAME_NUMBER=<n>` plays it again on the pygame board from its recorded seed and moves: pause, step, undo and redo, and the belief layer, as when watching a game. Without make: `uv run traces <path> [--game <n>]` and `uv run python -m whitechapel.ui.client --replay <trace> --game <n>`.

A trace of another version of the game (`Game.version`) is refused: its games no longer play the same.

## Probe a trace

A probe answers one question about traced games, by replaying their positions; it plays no new games and trains nothing ([telemetry](telemetry.md#probes)).

1. **The probes there are:** `make probe` (or `uv run probe`) lists each with its question and settings: `kinds`, `moved`, `agreement`, `rewards`, `critic`, and Whitechapel's `jack-spot` and `shaper-moves`.
2. **On one trace:** `make probe PROBE=moved TRACE=training/checkpoints/<run>/traces/eval-49152` prints its answer and its numbers, and saves them beside the trace: `traces/probes/moved/eval-49152.json`. A probe's settings go in `ARGS`, after the path: `make probe PROBE=agreement TRACE=<trace> ARGS="--players heuristic cheater"`.
3. **On a run, as a curve:** `make probe PROBE=moved TRACE=training/checkpoints/<run>` prints a line of numbers per trace below the folder, each result saved. A trace the probe can't answer (no learner, no start network) is listed as refused, and the others still run.
4. **Several at once:** write a `[probes]` section (`active = ["moved", "critic"]`, and a `[probes.<name>]` table for a probe's settings) and run `make probe CONFIG=<file> TRACE=<path>`.
5. **A fresh critic next to the run's:** `make probe PROBE=critic TRACE=<trace> ARGS=--fresh` also trains a new critic of the run's critic's shape on every other game of the trace and compares both on the rest (`--epochs`, `--learning-rate`, `--seed`): a run's critic far below a fresh one has learned less than its inputs allow.

The probes that ask about the learner (`moved`, `agreement`, `rewards`, `critic`) take it as the side whose one player played every game: a run's network in its evaluations (when both sides kept one network, the evaluation's own, `evaluations/<decisions>.pt` for `eval-<decisions>`). `moved` needs the run's start network (a run that began from a new one has none), `rewards` and `critic` the run's reward settings, which every run's checkpoint records. A league's run diagnostics run four of them on each run's last evaluation (`make league-diagnostics`, [Reading a league](diagnostics.md)).

## Add a probe

A probe is one question over traced games ([telemetry](telemetry.md#probes)). The worked example is the toy one the probe framework's tests use, `packages/telemetry/tests/fakes/decisions.py` ("How many decisions each side makes per game", played on toy traces); `probes/kinds.py` is a shipped one.

1. **Its settings**, one frozen dataclass in its own file, each field made with `option(default, helpText)` (`core/option.py`), so it is a flag of `make probe` and a key of a `[probes.<name>]` table at once; a probe without settings uses `NoOptions`:

   ```python
   @dataclass(frozen=True)
   class DecisionsOptions:
       """The settings of the Decisions probe."""

       sides: list[str] = option(factory=list, helpText="the sides counted, by name (none: every side)")
   ```

2. **Its result**, a `ProbeResult` subclass in its own file with the fields its answer needs, `numbers()` (its headline numbers by name: what a folder's table and any plot read) and `text()` (the answer in a few sentences). It is saved as JSON beside the trace and read back by the probe's name.
3. **The probe**, a `Probe` subclass registered by name. Its docstring's first paragraph is its question, which `make probe` lists; `measure` reads the context's trace and replays the positions it needs (`positions(context, row, side=...)`), asking the game (`context.game`) or a player (`context.player(side, spec)`) there, never playing new games:

   ```python
   @PROBES.register("decisions")
   class Decisions(Probe):
       """How many decisions each side makes per game."""

       options = DecisionsOptions
       result = DecisionsResult

       def measure(self, context: ProbeContext) -> DecisionsResult:
           counted = Counter()
           for row in context.trace.games:
               counted.update(position.side.value for position in positions(context, row))
           sides = self.settings.sides or [side.value for side in context.game.sides]
           perGame = {side: counted[side] / len(context.trace.games) for side in sides}
           return DecisionsResult(**self.resultFields(context), perGame=perGame)
   ```

   A probe that knows no game goes in `packages/probes/src/thoth/probes/` (it may ask networks: `trainedPlayer`, `Learner`), a game's own in its package (Whitechapel's: `env/rl/probes/`, asking networks only through `Policy`, so the engine stays without torch). A trace it can't answer is a `ValueError` saying why.
4. **Its entry point:** import its module in the module the package names in its `thoth.probes` entry points (`probes/first_probes.py`; Whitechapel's `whitechapel.env.rl.probes`), which is how it registers.
5. **A test** on toy traces: record a few games through telemetry's `Recorder` (`packages/probes/tests/toy_traces.py`, `packages/telemetry/tests/probe_traces.py`), measure, and check the answer; `packages/probes/tests/test_result_files.py` reads every probe's result back.
6. **Run it:** `make probe PROBE=<name> TRACE=<trace or folder> ARGS="--<setting> ..."`, or name it in a config's `[probes] active`.

## Add a bot

1. Write one file in the game's policies, for Whitechapel `packages/env/src/whitechapel/env/rl/policies/<side>/`:

   ```python
   @POLICIES.register(Side.police, "patrol")
   class PatrolPolice(ScriptedPolicy[GameView]):
       """What it plays, in a sentence."""

       def act(self, env: GameView, rng: random.Random) -> int:
           return rng.choice(env.legalActions())
   ```

2. Import its module in that side's `__init__.py`, which is how it registers.
3. Add a test of what it does in `packages/env/tests/rl/test_policies.py`. That file already plays every registered bot through legal whole games.
4. Name it anywhere a policy is taken: `opponent = "patrol"`, a league's `pool`, `make play`. A scripted policy reads only what its side may know, unless it is a benchmark ([learning design](learning-design.md#8-scripted-policies), section 8).

## Add a shaper

A shaper is one potential formula for one side's rewards (`packages/env/src/whitechapel/env/rl/shaping/`).

1. **Measure it first:** how well it predicts a night's outcome on recorded games, and how much it moves a decision ([learning design](learning-design.md#rewards), "Measuring a shaper before training it").
2. **One class in its own file:** a `Shaper` subclass with `@SHAPERS.register(Side.police, "name")`. Give it `formula(game)`, built from the terms in `terms.py` (a new fact of the game becomes a new term there), and `scaleFactor()`, a constant with its reason beside it, sized to move about as much as an existing shaper. Import it in `shaping/__init__.py`.
3. **A test:** `packages/env/tests/rl/test_shaping.py` checks that every registered shaper's potential is its scale times its formula.
4. **Compare it:** run jobs in the game's study that differ in `[<side>.rewards] shaper` alone, next to `none` and today's shaper ([Start a study](#start-a-study)).

Shaping only moves reward earlier: a night's shaping adds up to zero (`core/turn_based_env.py`), so it can't change which play is best. The design is in the [learning design](learning-design.md#3-how-a-network-learns), section 3.

## Add a game

A game is a plug-in: its own package under `packages/<name>/`, in a namespace of its own (never `thoth`), that depends on `thoth-core` (and `thoth-telemetry` for probes of its own) and registers into the framework's entry-point groups, `thoth.games`, `thoth.policies` and `thoth.probes` (and `thoth.oracles` if it has a perfect player). The framework never imports it: a run finds it by the name it registers. The toy chase (`packages/toy/`, distribution `toy-chase`, the package `toychase` in `src/toychase/`) is the worked example: one small package that implements `Game` in full.

1. **Its sides:** a `str` enum with an `opponent` property (`toy_side.py`).
2. **Its environment:** a `TurnBasedEnv` subclass (`toy_env.py`) that writes only the rules: `newGame` (the game set up from its seed alone, so it replays from it), `sideToMove`, `legalActions`, `apply`, `ended`, `sideView` (what a side may know now: `runner_view.py`, `chaser_view.py`), and optionally `potential`, `eventRewards` and `shapingRestarts`. `ended` returns an `EpisodeEnd` whose `winner` is None for a draw, if the game has draws: no side gets an outcome reward, and every win rate counts it as half a win.
3. **Its rewards:** a `RewardSettings` (`toy_rewards.py`) and the option tables a run config may set (`toy_shared_reward_options.py`, `toy_side_reward_options.py`). A game rewarded by its outcome alone takes core's `OutcomeRewards` (`core/outcome_rewards.py`) as it is.
4. **Its representations:** each side's own, registered as `default`: an actor's representation (`runner_representation.py`, `chaser_representation.py`: the observation and the choices, from the side's view; for graph networks its `GraphSpec` too, `toy_graph.py`) and a critic's (`chaser_critic.py` adds the hidden home; `ActorObservationCritic`, `core/actor_observation_critic.py`, reads the actor's observation alone), all imported by one module (`representations.py`). A representation without a graph gets flat networks. A symmetric game registers its representations for both seats ([representations](representation.md)).
5. **The game:** a class with `@GAMES.register`, a `name` and a `version` (1, raised whenever a change makes the same seed and moves play another game) (`toy_game.py`) that answers the rest of `Game`: `symmetric`, episodes, metrics, `warmUp`, `rewardsFor`, `actionKind`, `env`. `symmetric` is False for a game whose sides differ. It is True when both sides are seats alike, with the same moves, observations (each from the mover's point of view) and rewards from either: then one network plays both seats, a run trains it from either seat, and a league keeps one population that plays itself ([learning design](learning-design.md#draws-and-symmetric-games)). The toy tic-tac-toe (`tictactoe_game.py`) is a small symmetric game.
6. **Its bots:** `ScriptedPolicy` subclasses with `@POLICIES.register` (`random_bot.py`, `greedy_bot.py`), all imported by one module (`bots.py`). A symmetric game's bots register for both seats. A game with a perfect player (a solved game: Connect Four, tic-tac-toe) may register it as a seat's **oracle**, `@ORACLES.register(side, name)` (`minimax_oracle.py`, imported by `oracles.py`, in the `thoth.oracles` group): one a seat, kept apart from the bots so no config can make it a teacher or an opponent; it only measures how far an agent is from perfect play (`make oracle`).
7. **Its entry points**, in its `pyproject.toml`:

   ```toml
   [project.entry-points."thoth.games"]
   toy = "toychase.toy_game"

   [project.entry-points."thoth.policies"]
   toy = "toychase.bots"

   [project.entry-points."thoth.actor_representations"]
   toy = "toychase.representations"

   [project.entry-points."thoth.critic_representations"]
   toy = "toychase.representations"
   ```

8. **Train it:** its study settings go in `research/<name>/` at the root: a run config (`train.toml`, `game = "<name>"`) and a league (`league.toml`) for `make train GAME=<name>` and `make league GAME=<name>`, and for a study of its own a benchmark and constraints ([Start a study](#start-a-study)). Test it as `packages/toy/tests/test_toy_game.py` does, with PettingZoo's `api_test` among others.

### Wrap an existing PettingZoo game

Connect Four (`packages/connectfour/`, the package `connectfour`) is the worked example: PettingZoo's `connect_four_v3` as a plug-in, with no rules of its own.

- **The environment** (`connect_four_env.py`) holds PettingZoo's raw env and adapts it to `TurnBasedEnv`: `newGame` resets it, `legalActions` reads its action mask, `apply` refuses an illegal move with a `ValueError` and then steps it, `ended` reads its terminations and rewards (no winner rewarded: a draw), and `sideView` gives the board (`connect_four_view.py`). Its `default` representation (`connect_four_representation.py`) is PettingZoo's observation from the mover's point of view, its choices the columns. A deterministic game replays from its moves whatever the seed.
- **The game** (`connect_four_game.py`) is `symmetric`, with one episode and `OutcomeRewards`; its representation has no graph, so the `mlp` network trains it as it is.
- **The bots** (`random_bot.py`, `greedy_bot.py`) ask the environment, which answers by PettingZoo's own rules (`winningColumns` tries a move on a scratch game).
- **A viewer** (`viewer.py`, `make connect-four`) draws with PettingZoo's `render_mode="human"`: it watches two players, replays a trace and lets a person play a seat ([its README](../packages/connectfour/README.md)).
- **Its study settings** are in `research/connect_four/`: a run and a league with small budgets (`make train GAME=connect_four`, `make league GAME=connect_four`), its benchmark, and its study's constraints.
- **Its tests** check that its games equal PettingZoo's move for move, the draw, the replay of a traced game, the bots and the viewer's logic, without opening a window. A tiny PPO run is in `tests/integration/`, since it needs the trainer.

## Add an auxiliary head

1. Declare the target in the side's critic graph's `auxiliary` (its critic's representation's `graph`): an `AuxiliaryTarget(name, truth, nodeType, prior)`. The truth must be one of the graph's privileged fields, which the critic's representation fills (Whitechapel's police: `jack_spot` in `env/rl/graph.py`, filled by `env/rl/representations/police_critic.py`).
2. Turn the heads on with `[<side>.actor] auxiliary = true` in a run config or a league. Tune the step under `[<side>.auxiliary]`.
3. Watch `update/auxiliary/<target>/one_of_n` in TensorBoard.

The design, its settings and checkpoints are in [Auxiliary heads](auxiliary-heads.md).
