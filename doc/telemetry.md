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

All fields are plain values (numbers, short strings), the same columns for every game.

**A game** (one row per game):

| Field | What |
|---|---|
| `trace` | which trace it belongs to (a run's evaluation, a sample of its training, a league's match) |
| `game`, `seed`, `episode` | the game's number in its trace, its seed, the episode played (the game's own names, `Game.episodes`) |
| `players` | each side's player spec (a bot's name, a checkpoint's path), keyed by the game's side names |
| `winner`, `hits` | the winning side, and which of the game's metrics the game met (`EpisodeEnd`: `Game.metrics` after `win`; Whitechapel's `arrest`) |
| `decisions`, `steps` | its length |
| `stretchEnds` | the steps where a stretch of play ended (`TurnBasedEnv.shapingRestarts`: Whitechapel's nights; none when the game is one stretch) |
| `facts` | numbers the game reports about the finished game (below) |

**A decision** (one row per decision of every player, learner and opponents):

| Field | What |
|---|---|
| `step`, `side`, `player` | when, which side, which player |
| `action`, `legal` | the move chosen, how many were legal |
| `kind` | the decision's kind in the game's words (`Game.actionKind`: move, search, arrest) |
| `top` | the player's likeliest moves with their probabilities (`Policy.topActions`, a few of them; a bot without probabilities gives its moves alone) |
| `chosen`, `entropy` | the chosen move's probability, the entropy over the legal moves (networks) |
| `value` | the critic's estimate of the position (players with a critic) |
| `outcome`, `events`, `shaping` | the reward this decision earned, in its three parts (`TurnBasedEnv` computes them already) |
| `facts` | numbers the game reports about the position (below) |
| `playerFacts` | numbers the player reports about its own decision (below) |

**The game's own facts.** Two optional `Game` methods give named numbers, both empty unless a game says otherwise: `decisionFacts(env, side) -> dict[str, float]` about the position at a decision, and `gameFacts(env) -> dict[str, float]` about the game once it ends (Whitechapel's: who won each night). They are numbers the framework stores without knowing what they mean, so every column of a trace is the same for every game. They may include what the player can't see, since traces are read offline. Whitechapel's decision facts would be: the belief's size, the rank of Jack's true spot in it, the officers' distance to Jack, each shaper term's potential. A game that reports nothing returns an empty dict.

**The player's own facts.** The same pass-through for the player: a policy may report named numbers about how it decided (an auxiliary head's prediction, what a memory holds, how deep a search looked, the sub-decisions of a factored action: [Player pipeline](player-pipeline.md)). Bots and plain networks report nothing.

## An add-on

Telemetry is a separate concern from training: one switch in a run's config (`telemetry`, on by default) turns it on or off, and with it off nothing is wrapped and nothing is written. When it is on, a recorder wraps the evaluation environments and only reads: the game, its environment, the trainer and Tianshou don't know it is there. The recorder and the game's facts may read a position but never use the game's random numbers or change its state; a test plays the same evaluation with telemetry on and off and checks the outcomes, rewards and moves are the same.

**The learner's own columns come back by replay.** In a PPO run's evaluation the opponent moves inside the env's worker, where the recorder is, but the learner moves in the main process. So the learner's rows hold its moves and leave `top`, `chosen`, `entropy` and `value` empty, and a probe that wants them replays the game and asks the network as it was at that evaluation: the checkpoint every evaluation saves for a run to resume from (`evaluations/<decisions>.pt` in the run's folder). Players that move inside the worker (opponents, bots) fill those columns as they play.

## Where traces are written

| Who | Writes |
|---|---|
| a recorder wrapping the env (only when telemetry is on) | the game rows, each decision's action, legal moves, kind, reward parts (from `TurnBasedEnv`) and the game's facts |
| the player (a later step) | `top`, `chosen`, `entropy`, `value`, `playerFacts`; until then a probe gets them by replay, asking the player's checkpoint |
| a `TraceSink` (a core protocol) | receives the rows; the trainer's implementation writes files |

**A package of its own, `telemetry`** (`packages/telemetry/`, depending on `core` and `pyarrow`): the records, the recorder, the Parquet writer and reader, and the replay. `train` uses it to write a run's traces; `ui` and the probes use it to read and replay them. `core` and `env` gain no dependency, and nothing outside it knows the file format.

**Which games are traced**, set in a run's config (defaults in its config class):

| Games | Traced | Why |
|---|---|---|
| every evaluation game | all | a few hundred a time; they are what every verdict rests on |
| training games | a sample (one in `trace-every`, e.g. 20) | training plays millions of decisions |
| league matches | all | they are the meta-game |

**On disk**, next to what they describe, in Parquet (a columnar file every data tool reads; `pyarrow` in `train`'s dependencies):

```
training/checkpoints/<run>/traces/eval-<decisions>.games.parquet       a run's evaluation after that many decisions: its games
training/checkpoints/<run>/traces/eval-<decisions>.decisions.parquet   and their decisions
training/checkpoints/<run>/traces/train-<round>.parquet          a sample of its training games
training/leagues/<name>/traces/matches-<generation>.parquet       a league's matches
```

Each file carries its schema's version in its metadata, so a run in progress keeps loading when the schema grows ([guidelines](guidelines.md), "Saved data"). Size: an evaluation of 300 games of about 200 decisions is about 60,000 rows, a few MB.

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

Most probes need no replay: win rates per opponent, outcome against shaping, decisions of each kind, entropy, the critic's explained share, and how a game fact moves are all columns of the traces. Replay is for asking someone else: another network (how far the policy moved), a bot (agreement), a fresh critic.

Today's probes become registered probes: evaluations per opponent, training curves (from traces, which ends the one-tag-name problem), the policy probe, the critic and agreement probes (from PR #71's branch, which then drops its own), the hidden-state check and the shaper moves (with Whitechapel's facts). `make probe ARGS="--probe <name> --traces <folder>"` runs one; the league's diagnostics and a selection's report call them by name.

## What stays as it is

- **TensorBoard** keeps the live curves of a run while it trains; traces are for questions asked afterwards.
- **The verdicts** (a run's evaluations, patience, a selection's, the league's) are computed as today; their games are now traced too.
- **Checkpoints** stay the only way a network is saved (`agents/checkpoint.py`).

## The requirement replay rests on

A game replays exactly from its seed and its actions. It holds for Whitechapel's engine (its golden games), and must hold for every game's environment: a test per game plays games, replays them from their traces, and checks every position and reward is the same. A game that can't replay still traces; its probes then can't ask about positions.

## Order of work (one PR)

1. **The records:** the `telemetry` package; a checkpoint at every evaluation (`evaluations/<decisions>.pt`); the `telemetry` switch; the recorder wrapping a PPO run's evaluation environments (what the environment shows: the games, each decision's side, player, action, legal moves, kind, reward parts, the game's facts); `Game.decisionFacts` and `Game.gameFacts` (empty for both games); the two Parquet files per evaluation; the replay, with its test for the toy game and Whitechapel; the test that an evaluation is the same with telemetry on and off.
2. **Replay in the UI:** the `replay` mode of `make play`.
3. **Probes:** `Traces`, `ProbeContext` with replay, `PROBES`, `make probe`; today's evaluations, training curves and policy probe moved onto traces; the league's diagnostics through them.
4. **More games traced:** an imitate run's evaluations, the training sample, the league's matches, the UI's games; the player's columns, written by the players that move inside the recorder's reach.
5. **The rest of the probes:** critic and agreement (from PR #71's branch), and Whitechapel's facts with the hidden-state and shaper-moves probes.
6. **Docs:** architecture's "Where telemetry and probes attach", the how-to's "Add a probe".

## Open questions

- **The training sample's rate:** one game in 20 is a guess; measuring the cost per traced game in step 1 sets it.
- **How many top moves** a decision keeps (3 is the guess): enough for agreement and how decided a player is, without a column per legal move.
- **Whether a training game's `value`** is the one PPO computes when it learns (after the game) or one asked for while it plays (an extra critic call per decision).
