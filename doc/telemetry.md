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

**A package of its own, `telemetry`** (`packages/telemetry/`, depending on `core`, `pettingzoo` and `pyarrow`): the records, the recorder, the Parquet writer and reader (`telemetry/trace_files.py`), and the replay (`telemetry/replay.py`: `replay(game, trace, gameRow)` yields the env at each decision). `train` uses it to write a run's traces; `ui` and the probes will use it to read and replay them. `core` and `env` gain no dependency, and nothing outside it knows the file format.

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

A traced game can be watched on the board as it was played: `make play ARGS="--replay <trace folder> --game <number>"`, a mode next to `watch`, `police` and `jack`. The replay steps the game's environment from the game's seed with its recorded actions (the same replay the probes use), and the board shows each position, forwards and back. A game played or watched in the UI can be recorded the same way, so it can be replayed or probed later.

## Probes

A probe answers one question over traces:

```python
@PROBES.register("policy-moved")
class PolicyMoved(Probe):
    """How far a run's policy moved: on its last evaluation's positions, how often
    its likeliest move differs from its start network's, and their KL."""

    def measure(self, traces: Traces, context: ProbeContext) -> ProbeResult: ...
```

- **`Traces`** opens a run's, a selection's or a league's traces as tables, filtered by trace, side or player.
- **`ProbeContext`** gives what a probe may need beyond the traces: `replay(game)` (the game's positions rebuilt, one environment state per decision) and `player(spec)` (a bot or a checkpoint, to ask about a position).
- **`ProbeResult`** is named numbers and a short text, saved as JSON beside the traces it read, so a report or the research crew reads it back.
- **`PROBES`** is a registry like the others (`core/registry.py`), with an entry-point group, so a game's package can bring probes of its own (Whitechapel's hidden-state probe).

Win rates per opponent need no replay: they are the game rows. Everything about a position (decisions of each kind, outcome against shaping, entropy, the critic's explained share, how a game fact moves) is computed on the replayed positions, by asking the game or a player there: the trace's own network (its evaluation's checkpoint), another network (how far the policy moved), a bot (agreement), a fresh critic.

Today's probes become registered probes: evaluations per opponent, training curves (from traces, which ends the one-tag-name problem), the policy probe, the critic and agreement probes (from PR #71's branch, which then drops its own), the hidden-state check and the shaper moves (with Whitechapel's facts). `make probe ARGS="--probe <name> --traces <folder>"` runs one; the league's diagnostics and a selection's report call them by name.

## What stays as it is

- **TensorBoard** keeps the live curves of a run while it trains; traces are for questions asked afterwards.
- **The verdicts** (a run's evaluations, patience, a selection's, the league's) are computed as today; their games are now traced too.
- **Checkpoints** stay the only way a network is saved (`agents/checkpoint.py`).

## The requirement replay rests on

A game replays exactly from its seed and its actions. It holds for Whitechapel's engine (its golden games), and must hold for every game's environment: a test per game plays games, replays them from their traces, and checks every position and reward is the same. A game that can't replay still traces; its probes then can't ask about positions.

## Order of work (one PR)

1. **The records:** the `telemetry` package (the game and decision rows, the recorder, the Parquet writer and reader, the replay, with its tests for the toy game and Whitechapel); each game's seed kept by `TurnBasedEnv`; `Game.version` in each trace file; a checkpoint at every evaluation (`evaluations/<decisions>.pt`); the `telemetry` switch; the recorder wrapping a PPO run's evaluation environments and the two Parquet files per evaluation; the test that an evaluation is the same with telemetry on and off.
2. **Replay in the UI:** the `replay` mode of `make play`.
3. **Probes:** `Traces`, `ProbeContext` with replay, `PROBES`, `make probe`; today's evaluations, training curves and policy probe moved onto traces; the league's diagnostics through them.
4. **More games traced:** an imitate run's evaluations, the league's matches, the UI's games.
5. **The rest of the probes:** critic and agreement (from PR #71's branch), and Whitechapel's measures of a position (the belief, Jack's hidden spot, the shapers' terms) with the hidden-state and shaper-moves probes.
6. **Docs:** architecture's "Where telemetry and probes attach", the how-to's "Add a probe".
