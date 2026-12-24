# Telemetry: game traces and probes

The design for what played games leave behind, and how measurements are built on it. It is the ground the research loop (PR #71) will stand on: its crew writes new probes over the same traces instead of new ways of playing games. How the framework is put together is in [Architecture](architecture.md).

## Why

Every played game (a training rollout, an evaluation, a league match) leaves only counts behind: wins and games, and TensorBoard curves. So every probe after the first replays games of its own and rebuilds the same raw facts in its own way:

| Probe | Measures | Its own games |
|---|---|---|
| evaluations (every run) | win rate per eval opponent | plays them, keeps only the counts |
| training curves (`train/diagnostics/training_curves.py`) | entropy, critic loss, training return early against late, first and last evaluation | none: reads TensorBoard (by one tag name, so a run measured by another metric reads as unevaluated) |
| policy probe (`train/diagnostics/run_probe.py`) | how far the policy moved from its start (changed moves, KL), entropy, decisions of each kind, outcome against shaping per game, how much of the return the critic explains | replays new games, asking the start network at each decision |
| critic probe (PR #71's branch) | the critic's explained share on held-out games, and a fresh critic's | replays games, records returns and values |
| agreement probe (PR #71's branch) | how often a network picks a bot's or teacher's move | replays games, asks both at each decision |
| hidden-state check (a one-off script) | how well the belief or a learned head locates Jack | replays games, reads the hidden truth |
| shaper moves (a one-off script) | how much each shaper's potential moves a decision, and how often | replays games, computes the potentials |

The facts they rebuild are the same few: who acted, what was legal, what was chosen and how likely it was, the critic's value, the reward split into its parts, the decision's kind, and facts of the game a player can't see. A framework can't know in advance which question comes next, so it records those facts once, for every game it plays, and lets measurements be written over them.

## The idea

1. **Games emit traces:** a small record per game and per decision, written by the code every game already goes through, the same for every game.
2. **Positions are recovered by replay, not stored.** A game's engine is deterministic given its seed and its moves (the golden games rely on it), so a trace keeps the seed and the actions, and any position can be rebuilt exactly. Observations, which are large, are never written.
3. **Probes are functions over traces**, registered by name: they read traces, and replay positions when they need to ask another player about them.

## What a trace holds

Only what a replay can't rebuild: a game's seed, who played it, and the moves. Everything else about a decision (what was legal, its kind, the reward and its parts, what the game measures there, the hidden state, what a player thinks of the position) comes back by replaying the game to it, so a probe computes it from the position when it needs it, and a new question needs no new column. All fields are plain values, the same columns for every game.

**A game** (one row per game, `telemetry/game_row.py`):

| Field | What |
|---|---|
| `trace` | which trace it belongs to (a run's evaluation: `eval-<decisions>`) |
| `game`, `seed`, `episode` | the game's number in its trace, its seed (`TurnBasedEnv.gameSeed()`), the episode played (the game's own names, `Game.episodes`) |
| `players` | each side's player spec (a bot's name, a checkpoint's path), keyed by the game's side names |
| `winner` | the winning side: kept as a check, since a replay that plays the same game must end with the same winner |

**A decision** (one row per decision of every player, learner and opponents, `telemetry/decision_row.py`): `game`, `step` (from 0), `side` and `action`. Nothing else.

**Seeds.** Every game has a seed of its own, kept by `TurnBasedEnv`: the one a reset gives, or when a reset gives none (a run's envs are seeded once, then reset without one), the next of the env's own stream of seeds, which the last seeded reset started; the game is set up from that seed alone (`newGame`). This holds with telemetry off too, so a game played anywhere can be played again from its seed.

**Versions.** Each file's metadata holds the trace's name, its game, the game's version (`Game.version`, an int: raised by every change after which the same seed and moves make another game, the moment its golden games would be recorded again) and the trace format's version (`FORMAT_VERSION`, `telemetry/trace_files.py`). The replay refuses a trace of another game version, and the reader a file of another format version.

## An add-on

Telemetry is a separate concern from training: one switch in a run's config (`telemetry`, on by default; a league's and a selection's runs take that default) turns it on or off, and with it off nothing is wrapped and nothing is written. When it is on, a recorder (`telemetry/recorder.py`) wraps the game's environment inside each of a PPO run's evaluation envs (`train/traced_single_agent_env.py`) and only reads: the game, its environment, the trainer and Tianshou don't know it is there. It asks the env for the game's seed, the side to move, the winner, and is told each move; it never uses the game's random numbers or changes its state. A test plays the same run with telemetry on and off and checks its evaluations are the same, and the toy and Whitechapel games play the same move for move with a recorder or without.

**The players' own columns come back by replay.** A trace keeps no player's probabilities, entropy, critic value or own facts: a probe that wants them replays the game and asks the player at each position. For a PPO run's learner, that is the network as it was at that evaluation: the checkpoint every evaluation saves (`evaluations/<decisions>.pt` in the run's folder, with last.pt's meta; also where a run could resume from), which the learner's player spec in the trace names.

## Where traces are written

| Who | Writes |
|---|---|
| a recorder wrapping the env (only when telemetry is on) | each finished game's row and its decisions, into a `Trace` (`telemetry/trace.py`) in the env's worker |
| the PPO run (`train/evaluation_traces.py`) | before each evaluation, a new trace and the learner's spec in every test env; after it, their traces joined into one and written as the evaluation's two files |

**A package of its own, `telemetry`** (`packages/telemetry/`, depending on `core`, `pettingzoo` and `pyarrow`): the records, the recorder, the Parquet writer and reader (`telemetry/trace_files.py`), and the replay (`telemetry/replay.py`: `replay(game, trace, gameRow)` yields the env at each decision). `train` uses it to write a run's traces, and `ui` to replay them on the board; the probes will read and replay them too. `core` and `env` gain no dependency, and nothing outside it knows the file format.

**Which games are traced:** evaluation games only, all of them (a few hundred a time; they are what every verdict rests on): a PPO run's evaluations now, later an imitate run's and the league's matches. Training games are not traced.

**On disk**, next to what they describe, in Parquet (a columnar file every data tool reads):

```
training/checkpoints/<run>/traces/eval-<decisions>.games.parquet       a run's evaluation after that many decisions: its games
training/checkpoints/<run>/traces/eval-<decisions>.decisions.parquet   and their decisions
training/checkpoints/<run>/evaluations/<decisions>.pt                  the network that evaluation played
training/leagues/<name>/traces/matches-<generation>.*.parquet          a league's matches (a later step)
```

Size: an evaluation of 300 games of about 200 decisions is about 60,000 decision rows of four small columns.

## Replay in the UI

A traced Whitechapel game can be watched on the pygame board as it was played: `make replay TRACE=<trace> GAME=<n>` (`uv run python -m whitechapel.ui.client --replay <trace> --game <n>`, which also takes the other keys of `packages/ui/config/play.toml`), the trace being its base path (`.../traces/eval-49152`) or either of its files. The client reads the trace, refuses one of another game or of another version of Whitechapel's (`Game.version`), and opens a play session from the game's recorded seed, its episode the session's single night (`night`) or whole game, with a `RecordedPolicy` (`telemetry/recorded_policy.py`) in each seat. The rest is the watch mode: the board, the belief layer, the log, pause, step, undo and redo. The window's title names the trace, the game's number and both players.

A `RecordedPolicy` is a core `Policy` that plays one side's recorded moves of one game, in order, in whatever drives the game (the game's env, a play session's view), so it knows no game. At each decision it checks that its side is to move and that the recorded move is legal there; where it isn't, the code plays another game than the one recorded, and it raises a ValueError naming the game and the step.

It rests on a play session's engine playing the env's game: the same seed and the same moves make the same game in both (the session's engine runs the belief, which draws from its own generator, never from the game's). A test (`tests/integration/test_session_replay.py`) records games through the env (the golden games' seeds and bots, and more; whole games and first nights) and replays each in a session with recorded seats: every recorded decision is played, the session's commands are the ones the env applied, and the winner is the same.

## Seeing what a trace holds

`uv run traces <path>` (`make traces TRACE=<path> [GAME=<n>]`, or `python -m whitechapel.telemetry`) prints what traces hold, as plain text in aligned columns. It reads the trace files alone, so it lists any game's traces; it never writes. Without a path it prints its usage. It has three levels:

- **A folder:** a line per trace anywhere below it (`*.games.parquet` with its `.decisions.parquet`), sorted by path: the path from the folder, the game and its version, the games, the decisions, each side's wins.

  ```
  $ make traces TRACE=training/checkpoints
  trace                    game  version  games  decisions  wins
  <run>/traces/eval-0      toy         1     20        161  runner 5, chaser 15
  <run>/traces/eval-1024   toy         1     20        131  runner 17, chaser 3
  <run>/traces/eval-2048   toy         1     20         77  runner 19, chaser 1

  3 traces
  ```

- **A trace** (its base path, or either of its files): a header (the trace's name, its game and version, the format's version, its games and decisions, and each side's players with the games each played: a PPO run's learner plays them all), then a line per game: its number, seed, episode, each side's player in short (a checkpoint's last path parts, a bot's name), the winner and its decisions. `--winner <side>` keeps the games a side won, `--player <text>` those where some side's player spec contains the text; the last line says how many games matched.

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

- **A game** (`GAME=<n>`, `--game <n>`; numbered from 0, in the order the trace's games finished): the game's row, every decision (step, side, action), and how to watch it on the board.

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

  Watch it on the board: make replay TRACE=training/checkpoints/<run>/traces/eval-2048 GAME=1
    or: uv run python -m whitechapel.ui.client --replay training/checkpoints/<run>/traces/eval-2048 --game 1
  ```

A path that isn't a folder or a trace, a file of another format, or a game the trace doesn't have is said in one sentence, with exit code 1.

## Probes

A probe answers one question about traced games. It reads a trace and replays the positions it needs, asking the game or a player there; it never writes to a trace and never plays new games. Probes are separate from training: nothing in the trainer, a selector or the league runs them. They are run by hand when a question needs them, and their uniform definition (a name, settings, a result) lets a runner be wired in later without changing them.

```python
@PROBES.register("agreement")
class Agreement(Probe):
    """How often the learner picks the same move as each of the given players, at the learner's own positions."""

    options = AgreementOptions  # its settings, declared with option(): players = ["heuristic"]

    def measure(self, context: ProbeContext) -> AgreementResult: ...
```

| Piece | What it is |
|---|---|
| `Probe` | a class registered by name in `PROBES` (a registry like the others, with an entry-point group, so a game's package can bring probes of its own); its docstring is its question, its settings an options class |
| `ProbeContext` | what a probe may use: the trace, the game, `replay(game)` (the environment at each decision) and `player(spec)` (a bot or a checkpoint to ask about a position) |
| `ProbeResult` | the parent of every probe's result: which probe, its settings, the trace, the game version; `numbers()`, the headline numbers any reader can list or plot without knowing the probe; `text()`, a few sentences; saved as JSON beside the trace (`traces/probes/<probe>/<trace>.json`) and read back through `PROBES` by the probe's name. Each probe's own result class adds the fields its answer needs |

**In a config**, the same shape wherever probes are named:

```toml
[probes]
active = ["moved", "agreement"]  # the probes to run, by name

[probes.agreement]               # a probe's own settings, under its name
players = ["heuristic", "cheater"]
```

A probe without settings needs no table; a table for a probe not in `active` is kept and doesn't run; an unknown name or setting is refused when the file loads. One function reads the section into ready probes.

**By hand:** `uv run probe` lists the registered probes with their questions; `uv run probe <name> <folder or trace> [--<setting> ...]` runs one (a folder: one line per trace, so a run's evaluations or a selection's candidates read as a curve); `uv run probe --config <file> <path>` runs a config's active probes. `make probe PROBE=<name> TRACE=<path>` does the same.

**The package:** `packages/probes` (`core`, `telemetry`, `agents`), so probes can ask networks while `telemetry` stays without torch, and nothing about them depends on the trainer.

**The first probes:**

| Probe | Its question |
|---|---|
| `kinds` | how many decisions of each kind a side makes per game (`Game.actionKind`) |
| `moved` | how far the learner's policy has moved from its start network, at its own positions: how often its likeliest move differs, the KL between them, its entropy |
| `agreement` | how often the learner picks the same move as each of the given players |

Later ones: outcome against shaping per game (`rewards`, with the run's reward settings from its checkpoint), how much of the return the critic explains (`critic`), and Whitechapel's own (the hidden-state check, the shaper moves); then the league's diagnostics and the training-curves reader on probes.

## What stays as it is

- **TensorBoard** keeps the live curves of a run while it trains; traces are for questions asked afterwards.
- **The verdicts** (a run's evaluations, patience, a selection's, the league's) are computed as today; their games are now traced too.
- **Checkpoints** stay the only way a network is saved (`agents/checkpoint.py`).

## The requirement replay rests on

A game replays exactly from its seed and its actions. It holds for Whitechapel's engine (its golden games), and must hold for every game's environment: a test per game plays games, replays them from their traces, and checks every position and reward is the same. A game that can't replay still traces; its probes then can't ask about positions.

## Order of work (one PR)

1. **The records:** the `telemetry` package (the game and decision rows, the recorder, the Parquet writer and reader, the replay, with its tests for the toy game and Whitechapel); each game's seed kept by `TurnBasedEnv`; `Game.version` in each trace file; a checkpoint at every evaluation (`evaluations/<decisions>.pt`); the `telemetry` switch; the recorder wrapping a PPO run's evaluation environments and the two Parquet files per evaluation; the test that an evaluation is the same with telemetry on and off.
2. **Replay in the UI:** `RecordedPolicy`; the client's replay (`make replay`), with the test that a session plays a traced game as the env played it; the `traces` command (`make traces`).
3. **Probes:** `Traces`, `ProbeContext` with replay, `PROBES`, `make probe`; today's evaluations, training curves and policy probe moved onto traces; the league's diagnostics through them.
4. **More games traced:** an imitate run's evaluations, the league's matches, the UI's games.
5. **The rest of the probes:** critic and agreement (from PR #71's branch), and Whitechapel's measures of a position (the belief, Jack's hidden spot, the shapers' terms) with the hidden-state and shaper-moves probes.
6. **Docs:** architecture's "Where telemetry and probes attach", the how-to's "Add a probe".
