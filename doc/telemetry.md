# Telemetry: game traces and probes

The design for what played games leave behind, and how measurements are built on it. It is the ground the research loop (PR #71) will stand on: its crew writes new probes over the same traces instead of new ways of playing games. How the framework is put together is in [Architecture](architecture.md).

## Why

A played game (a training rollout, an evaluation, a league match, a game on the board) leaves only counts behind unless it is traced: wins and games, and TensorBoard curves. Every measurement after the first would then replay games of its own and rebuild the same raw facts in its own way:

| Question | Needs, at each decision |
|---|---|
| how far a run's policy moved from its start (changed moves, KL), its entropy | the position, and both networks' move probabilities there |
| how much of the return the critic explains, and a fresh critic's | the position, the critic's value, the rewards that followed |
| decisions of each kind, outcome against shaping per game | the decision's kind, the reward split into its parts |
| how often a network picks a bot's or teacher's move | the position, both players' choices |
| how well the belief or a learned head locates Jack | the position's hidden truth, the belief, the head's prediction |
| how much each shaper's potential moves a decision | the potentials before and after it |

The facts are the same few: who acted, what was legal, what was chosen and how likely it was, the critic's value, the reward split into its parts, the decision's kind, and facts of the game a player can't see. A framework can't know in advance which question comes next, so it records the games once, for every game it evaluates or shows, and lets measurements be written over them.

## The idea

1. **Games emit traces:** a small record per game and per decision, written by the code every game already goes through, the same for every game.
2. **Positions are recovered by replay, not stored.** A game's engine is deterministic given its seed and its moves (the golden games rely on it), so a trace keeps the seed and the actions, and any position can be rebuilt exactly. Observations, which are large, are never written.
3. **Probes are functions over traces**, registered by name: they read traces, and replay positions when they need to ask another player about them.

## What a trace holds

Only what a replay can't rebuild: a game's seed, who played it, and the moves. Everything else about a decision (what was legal, its kind, the reward and its parts, what the game measures there, the hidden state, what a player thinks of the position) comes back by replaying the game to it, so a probe computes it from the position when it needs it, and a new question needs no new column. All fields are plain values, the same columns for every game.

**A game** (one row per game, `telemetry/game_row.py`):

| Field | What |
|---|---|
| `trace` | which trace it belongs to (a run's evaluation: `eval-<decisions>`; a league's matches: `matches-<generation>`; a game on the board: the time it ended) |
| `game`, `seed`, `episode` | the game's number in its trace, its seed (`TurnBasedEnv.gameSeed()`), the episode played (the game's own names, `Game.episodes`) |
| `players` | each side's player spec (a bot's name, a checkpoint's path relative to the root, `human` for a person's seat on the board), keyed by the game's side names |
| `winner` | the winning side, or `draw` for a game without one: kept as a check, since a replay that plays the same game must end with the same winner |

**A decision** (one row per decision of every player, learner and opponents, `telemetry/decision_row.py`): `game`, `step` (from 0), `side` and `action`. Nothing else.

**Seeds.** Every game has a seed of its own, kept by `TurnBasedEnv`: the one a reset gives, or when a reset gives none (a run's envs are seeded once, then reset without one), the next of the env's own stream of seeds, which the last seeded reset started; the game is set up from that seed alone (`newGame`). This holds with telemetry off too, so a game played anywhere can be played again from its seed.

**Versions.** Each file's metadata holds the trace's name, its game, the game's version (`Game.version`, an int: raised by every change after which the same seed and moves make another game, the moment its golden games would be recorded again) and the trace format's version (`FORMAT_VERSION`, `telemetry/trace_files.py`). The replay refuses a trace of another game version, and the reader a file of another format version.

## An add-on

Telemetry is a separate concern from training. Each switch turns it on or off, and with it off nothing is wrapped and nothing is written: a run's `telemetry` (`TrainConfig`, on by default; a selection's runs take that default), a league's `telemetry` (`LeagueConfig`, its default TrainConfig's), one switch for both its runs' evaluations and its matches, and the pygame client's `--record`/`--no-record` (on by default). When it is on, a recorder (`telemetry/recorder.py`) wraps the game's environment and only reads: the game, its environment and the trainer don't know it is there (a run's evaluations are matches, so Tianshou never sees a traced game). It asks the env for the game's seed, the side to move, the winner, and is told each move; it never uses the game's random numbers or changes its state. A test plays the same run with telemetry on and off and checks its evaluations are the same, another the same match traced and not, and the toy and Whitechapel games play the same move for move with a recorder or without.

**The players' own columns come back by replay.** A trace keeps no player's probabilities, entropy, critic value or own facts: a probe that wants them replays the game and asks the player at each position. For a run's learner, that is the network as it was at that evaluation: the checkpoint every evaluation saves, whatever the run's objective (`evaluations/<decisions>.pt` in the run's folder, with last.pt's meta; also where a run could resume from), which the learner's player spec in the trace names (the names: `telemetry/evaluation_names.py`).

## Where traces are written

| Who | Writes |
|---|---|
| a recorder wrapping the env (only when telemetry is on) | each finished game's row and its decisions, into a `Trace` (`telemetry/trace.py`) in the env's worker |
| a match (`train/matches/matches.py`, a `MatchJob` with `traced`) | its games through a recorder in its worker, returned with its tally (`PlayedMatch`), the players the job's specs (checkpoints relative to the root); the one place in the trainer a recorder wraps an env |
| a run, PPO or imitate (`train/run_evaluator.py`) | each evaluation's matches (`train/evaluation_matches.py`), joined in game order (the eval opponents' order, each one's games in theirs) into `eval-<decisions>` (an imitate run's decisions: those it learned from), the learner named by the evaluation's checkpoint; an imitate run's teacher's games on the same seeds, `teacher` |
| the league (`train/league/match_traces.py`) | every match's games added to its generation's trace, `matches-<generation>` (the bootstrap's: `matches-0`), written again after each match, so a crash keeps the matches played; a resumed generation continues it |
| the pygame client (`ui/client/play_recorder.py`) | a game played or watched, once it ends: the session's seed and episode, its players, each decision's side and action id (the session keeps them in TurnView's terms, `Session.decisions`), the winner; one trace per game, its game numbered 0. A game left unfinished leaves nothing, a replay is never recorded, and a game with a mirrored seat isn't (the engine doesn't play it as the env: a mirrored Jack is unknown to it, a mirrored side's nights are set up at the board) |

**A package of its own, `telemetry`** (`packages/telemetry/`, depending on `core`, `pettingzoo` and `pyarrow`): the records, the recorder, the Parquet writer and reader (`telemetry/trace_files.py`), and the replay (`telemetry/replay.py`: `replay(game, trace, gameRow)` yields the env at each decision). `train` uses it to write a run's traces, `ui` to replay them on the board, and the probes to read and replay them (the probe framework is in it too: [Probes](#probes)). `core` gains no dependency, and nothing outside it knows the file format.

**Which games are traced:** the games that are evaluated or shown, all of them (a few hundred a time; they are what every verdict rests on): a run's evaluations, PPO or imitate (and an imitate run's teacher's), the league's matches (its table, top-ups, probes and checks, benchmarks), and the games played or watched on the board. Training games are not traced.

**On disk**, next to what they describe, in Parquet (a columnar file every data tool reads):

```
training/checkpoints/<run>/traces/eval-<decisions>.games.parquet       a run's evaluation after that many decisions: its games
training/checkpoints/<run>/traces/eval-<decisions>.decisions.parquet   and their decisions
training/checkpoints/<run>/traces/teacher.*.parquet                    an imitate run's teacher's games
training/checkpoints/<run>/evaluations/<decisions>.pt                  the network that evaluation played
training/leagues/<name>/traces/matches-<generation>.*.parquet          a league's matches in a generation
training/leagues/<name>/runs/<run>/traces/...                          its runs' evaluations, as above
training/play/traces/<YYYYMMDD-HHMMSS>.*.parquet                       a game played or watched on the board
<trace's folder>/probes/<probe>/<trace>.json                           a probe's result on a trace
```

Size: an evaluation of 300 games of about 200 decisions is about 60,000 decision rows of four small columns.

## Replay in the UI

A traced Whitechapel game can be watched on the pygame board as it was played: `make replay TRACE=<trace> GAME=<n>` (`uv run python -m whitechapel.ui.client --replay <trace> --game <n>`, which also takes the other keys of `packages/ui/config/play.toml`), the trace being its base path (`.../traces/eval-49152`) or either of its files. The client reads the trace, refuses one of another game or of another version of Whitechapel's (`Game.version`), and opens a play session from the game's recorded seed, its episode the session's single night (`night`) or whole game, with a `RecordedPolicy` (`telemetry/recorded_policy.py`) in each seat. The rest is the watch mode: the board, the belief layer, the log, pause, step, undo and redo. The window's title names the trace, the game's number and both players.

A `RecordedPolicy` is a core `Policy` that plays one side's recorded moves of one game, in order, in whatever drives the game (the game's env, a play session's view), so it knows no game. At each decision it checks that its side is to move and that the recorded move is legal there; where it isn't, the code plays another game than the one recorded, and it raises a ValueError naming the game and the step.

It rests on a play session's engine playing the env's game: the same seed and the same moves make the same game in both (the session's engine runs the belief, which draws from its own generator, never from the game's). A test (`tests/integration/test_session_replay.py`) records games through the env (the golden games' seeds and bots, and more; whole games and first nights) and replays each in a session with recorded seats: every recorded decision is played, the session's commands are the ones the env applied, and the winner is the same.

**The other way round:** a game played or watched on the board is recorded (`make play`; `ARGS=--no-record` doesn't), and replays through the env and in a session alike: a test (`packages/ui/tests/test_play_recorder.py`) records sessions' games, whole and first nights, by bots and by people, and replays each through telemetry's replay and with recorded seats, to the same commands and winner. `make traces TRACE=training/play/traces` lists them, `make replay` watches one again.

## Seeing what a trace holds

`uv run traces <path>` (`make traces TRACE=<path> [GAME=<n>]`, or `python -m thoth.telemetry`) prints what traces hold, as plain text in aligned columns. It reads the trace files alone, so it lists any game's traces; it never writes. Without a path it prints its usage. It has three levels:

- **A folder:** a line per trace anywhere below it (a run's, a league's with its runs', the board's) (`*.games.parquet` with its `.decisions.parquet`), sorted by path: the path from the folder, the game and its version, the games, the decisions, each side's wins.

  ```
  $ make traces TRACE=training/checkpoints
  trace                    game  version  games  decisions  wins
  <run>/traces/eval-0      toy         1     20        161  runner 5, chaser 15
  <run>/traces/eval-1024   toy         1     20        131  runner 17, chaser 3
  <run>/traces/eval-2048   toy         1     20         77  runner 19, chaser 1

  3 traces
  ```

- **A trace** (its base path, or either of its files): a header (the trace's name, its game and version, the format's version, its games and decisions, and each side's players with the games each played: a run's learner plays them all), then a line per game: its number, seed, episode, each side's player in short (a checkpoint's last path parts, a bot's name), the winner and its decisions. `--winner <side>` keeps the games a side won (`--winner draw` the drawn ones), `--player <text>` those where some side's player spec contains the text; the last line says how many games matched.

  ```
  $ make traces TRACE=training/checkpoints/<run>/traces/eval-2048 ARGS="--player greedy"
  trace      eval-2048
  game       toy, version 1
  format     1
  games      20
  decisions  77
  players    runner  training/checkpoints/<run>/evaluations/2048.pt  20  games
             chaser  random                                          12  games
             chaser  greedy                                           8  games

  game        seed  episode  runner                         chaser  winner  decisions
     1  1985212732  full     <run>/evaluations/2048.pt      greedy  runner          3
     6  1618213898  full     <run>/evaluations/2048.pt      greedy  runner          3
  ...
  8 of 20 games
  ```

- **A game** (`GAME=<n>`, `--game <n>`; numbered from 0, in the order the trace's games finished): the game's row and every decision (step, side, action). How a game is watched is the game's own business: the framework knows no board, only the seed and the moves (`replay`, `RecordedPolicy`), which a game's viewer builds on (Whitechapel's board replays a trace: `make replay TRACE=<trace> GAME=<n>`).

  ```
  $ make traces TRACE=training/checkpoints/<run>/traces/eval-2048 GAME=1
  trace      eval-2048
  game       1 of 20 (numbered from 0)
  seed       1985212732
  episode    full
  runner     training/checkpoints/<run>/evaluations/2048.pt
  chaser     greedy
  winner     runner
  decisions  3

  step  side    action
     0  runner       7
     1  chaser       0
     2  runner       6

  ```

A path that isn't a folder or a trace, a file of another format, or a game the trace doesn't have is said in one sentence, with exit code 1.

## Probes

A probe answers one question about traced games. It reads a trace and replays the positions it needs, asking the game or a player there; it never writes to a trace and never plays new games. Probes are separate from training: nothing in a run, a selector or the league's generations runs them. They are run by hand when a question needs them (the `probe` command, or a config's `[probes]` with `--config`), and by the league's run diagnostics (`make league-diagnostics`, below); their uniform definition (a name, settings, a result) is what lets any caller run them.

```python
@PROBES.register("agreement")
class Agreement(Probe):
    """How often the learner picks the same move as each of the given players, at the learner's own positions."""

    options = AgreementOptions  # its settings, declared with option(): players = ["random"]
    result = AgreementResult

    def measure(self, context: ProbeContext) -> AgreementResult: ...
```

| Piece | What it is |
|---|---|
| `Probe` (`telemetry/probe.py`) | a class registered by name in `PROBES` (`telemetry/probe_registry.py`, a registry like the others, entry-point group `thoth.probes`, so a game's package brings probes of its own); its docstring's first paragraph is its question, `options` its settings class (`option()` fields, read like a command's options), `result` its result class |
| `ProbeContext` (`telemetry/probe_context.py`) | a protocol, what a probe may use: `trace`, `game`, `replay(gameRow, reads=, rewards=)` (the env at each decision, running what the players to be asked read, paid by those reward settings) and `player(side, spec)` (a bot or a checkpoint to ask about a position: a bot's name such as `random` plays both sides, so the side is named). `positions(context, gameRow, side=)` (`telemetry/trace_positions.py`) walks a game's decisions, each with its env |
| `ProbeResult` (`telemetry/probe_result.py`) | the parent of every probe's result: which probe, its settings, the trace, the game and its version; `numbers()`, the headline numbers any reader can list or plot without knowing the probe; `text()`, a few sentences; saved as JSON beside the trace (`traces/probes/<probe>/<trace>.json`, `telemetry/result_files.py`) and read back through `PROBES` by the probe's name. Each probe's own result class adds the fields its answer needs |

**The learner** of a trace (`probes/learner.py`) is the side whose one player played every game (a run's evaluation: its network, against its eval opponents in turn); when both sides kept one player, the side whose player is a checkpoint, if only one is, or else the one whose checkpoint is the network of the evaluation the trace is (`eval-<decisions>` and `evaluations/<decisions>.pt`: a main exploiter's evaluation against the other side's main). In a symmetric game (`Game.symmetric`) it is the player that played every game, in whichever seat (a run's evaluation plays half its games from each), narrowed the same way, and the probes ask it from the seat it played in each game (`Learner.seatIn`). A trace without one (a league's matches) is refused by the probes that ask about the learner.

**In a config**, the same shape wherever probes are named (`telemetry/probes_section.py`):

```toml
[probes]
active = ["moved", "agreement"]  # the probes to run, by name

[probes.agreement]               # a probe's own settings, under its name
players = ["heuristic", "cheater"]
```

A probe without settings needs no table; a table for a probe not in `active` is checked and doesn't run; an unknown name or setting, anywhere in the section, is refused when the file loads. One function (`probesFrom`) reads the section into ready probes.

**By hand:** `uv run probe` lists the registered probes with their questions and settings; `uv run probe <name> <folder or trace> [--<setting> ...]` runs one, its settings after the path (a trace: its text and numbers; a folder: a line of numbers per trace below it, so a run's evaluations or a selection's candidates read as a curve, and a trace the probe can't answer is listed as refused while the others run); `uv run probe --config <file> <path>` runs a config's active probes. Every result is saved beside its trace. `make probe PROBE=<name> TRACE=<path> [ARGS=...]` or `make probe CONFIG=<file> TRACE=<path>` does the same.

**The packages:** the framework is `telemetry`'s and needs no torch, so a game's probes stay without it: they ask a network only through its `Policy` (`topActions`, and `auxiliary(env)`, what a network's auxiliary heads predict, {} for any other player). `packages/probes` (`core`, `telemetry`, `agents`) holds the `probe` command, its context (`probes/trace_context.py`: players made by `agents.makePolicy`, once each) and the probes that know no game; Whitechapel's own are in `env` (`env/rl/probes/`, named in env's `thoth.probes` entry point). Tests without torch use `telemetry.testing`'s `BotContext`.

**The probes:**

| Probe | Package | Its question |
|---|---|---|
| `kinds` | `probes` | how many decisions of each kind each side makes per game (`Game.actionKind`) |
| `moved` | `probes` | how far the learner's policy has moved from its start network (its checkpoint's `init`), at its own positions: how often its likeliest move differs, the KL between them, its entropy (`agents/policy_change.py`) |
| `agreement` | `probes` | how often the learner picks the same move as each of the given players (`players`, `random` by default: what chance gives), each asked its top action with a generator seeded by the game's seed and the step |
| `rewards` | `probes` | each side's reward per game by its parts (outcome, events, shaping, and the shaping's sizes summed, since a game's shaping adds up to zero), paid with the learner's run's reward settings (its checkpoint's recorded `config.rewards`), per side and the learner's per opponent |
| `critic` | `probes` | how much of the learner's returns its critic explains at its positions, 1 - Var(returns - values) / Var(returns), its returns discounted by its run's gamma (`core/returns.py`); with `fresh`, a new critic of the run's critic's shape trained on every other game (seeded, `epochs` bounded, on the CPU) and both critics' shares on the other games (`probes/fresh_critic.py`) |
| `jack-spot` | `env` | how well the police locate Jack at their positions: his true spot's rank and the "one of N" (exp of the mean -log p of the truth, the auxiliary heads' `one_of_n`) under their belief, and under their network's `jack_spot` head when it has one; over the trace and per night |
| `shaper-moves` | `env` | for every registered shaper of each side, its potential's mean change per decision of its side within a night, and the share of decisions it moves at |

**The league's run diagnostics** (`train/league/diagnostics.py`, `make league-diagnostics`, [Reading a league](diagnostics.md)) run `moved`, `critic`, `rewards` and `kinds` at their defaults on each finished run's last evaluation trace (`TraceAnswers`, `probes/trace_answers.py`: a result kept beside the trace with the probe's settings is read back, so a run is probed once), and write `report/runs.txt` from their results, next to what only training writes to TensorBoard (entropy, critic loss, training returns) and the run's first and last evaluation from its own record ([Reading a run in TensorBoard](tensorboard.md)).

## What stays as it is

- **TensorBoard** keeps the live curves of a run while it trains; traces are for questions asked afterwards.
- **The verdicts** (a run's evaluations, patience, a selection's, the league's) are computed from the games' counts as they are played; the traces sit beside them, for the questions asked afterwards.
- **Checkpoints** stay the only way a network is saved (`agents/checkpoint.py`).

## The requirement replay rests on

A game replays exactly from its seed and its actions. It holds for Whitechapel's engine (its golden games), and must hold for every game's environment: a test per game plays games, replays them from their traces, and checks every position and reward is the same. A game that can't replay still traces; its probes then can't ask about positions.

## Order of work (one PR)

What exists, each part built on the ones before it:

1. **The records:** the `telemetry` package (the game and decision rows, the recorder, the Parquet writer and reader, the replay, with its tests for the toy game and Whitechapel); each game's seed kept by `TurnBasedEnv`; `Game.version` in each trace file; a checkpoint at every evaluation (`evaluations/<decisions>.pt`); the `telemetry` switch; the two Parquet files per evaluation; the test that an evaluation is the same with telemetry on and off.
2. **Replay in the UI:** `RecordedPolicy`; the client's replay (`make replay`), with the test that a session plays a traced game as the env played it; the `traces` command (`make traces`).
3. **Probes:** the framework in `telemetry` (`Probe`, `PROBES`, `ProbeResult`, the `ProbeContext` protocol, `positions`, the `[probes]` section, the result files), `Policy.auxiliary`, the `probes` package (the `probe` command, `make probe`, which runs a config's `[probes]` by hand with `--config`; its context; and `kinds`, `moved`, `agreement`, `rewards`, `critic`), and Whitechapel's `jack-spot` and `shaper-moves` in `env`.
4. **More games traced:** a traced `MatchJob` (`PlayedMatch`); every run's evaluations played as matches, one evaluation for both objectives (`train/run_evaluator.py`), and an imitate run's teacher's games; the league's matches (`matches-<generation>`) and its runs' evaluations, under the league's one `telemetry`; the games on the board (`PlayRecorder`, `--no-record`), with the test that a recorded game replays through the env and in a session.
5. **Diagnostics on probes:** the league's run diagnostics run `moved`, `critic`, `rewards` and `kinds` on each run's last evaluation trace; the training curves read from TensorBoard only what training writes there, and the evaluations from the run's own record (`runEvaluations`); `critic`'s `fresh`.
6. **Docs:** this design; architecture's "Where telemetry and probes attach"; the how-to's "Add a probe"; [Reading a league](diagnostics.md)'s run diagnostics.
