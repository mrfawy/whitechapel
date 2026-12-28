<p align="center"><img src="doc/images/thoth_logo.png" alt="THOTH" width="520"></p>

# THOTH

**The strongest reinforcement-learning player for any two-player, turn-based game, found by an AI agent while you sleep.**

<p align="center"><img src="doc/images/connect_four_study.png" alt="A Connect Four study: each job's player by rating, climbing from the greedy bot's 440 Elo to about 1,800" width="820"></p>

*A day of Connect Four on a laptop's CPU. Over 54 jobs a research agent went from a plain baseline to about 1,800 Elo. Along the way it wrote a search bot to imitate, designed threat features, and trained by self-play and in leagues. Each dot is one job's player:*
- *orange dots beat the benchmark and joined it, so every player after them had to beat them too;*
- *grey dots were tried and didn't make it;*
- *the star is the player to deploy.*

The idea: give an AI agent a game and let it find, on its own, how to train the strongest player for it. It forms a hypothesis and writes what the hypothesis needs (features, networks, bots, rewards, training settings). Then it trains a player, measures it on the game's benchmark, keeps it if it plays better, and repeats. You come back to a log of experiments and a stronger player.

You don't touch the training code as you normally would. You set up the study, the agent does the research, and THOTH does the training: PPO, copying a teacher, and self-play in a population league where every player's weaknesses are hunted down.

## How it works

```mermaid
flowchart LR
    game["Your game<br/>a plug-in: its rules"]
    agent["Research agent<br/>forms a hypothesis,<br/>writes what it needs"]
    train["Training<br/>PPO, imitation,<br/>population league"]
    bench["Benchmark<br/>rates every player;<br/>the best join it, the bar rises"]
    best(["The strongest player"])
    you(["You"])

    agent -- "an experiment" --> train
    game --> train
    train -- "a player" --> bench
    bench -- "its rating: keep or discard" --> agent
    bench --> best
    you -. "the budget" .-> train
    you -. "the ruler" .-> bench
```

Each game's study lives in `research/<game>/`, and three parts matter:

| | What | Who edits it |
|---|---|---|
| **the ruler** | `benchmark.toml`: the bots every player is measured against. A player that beats the benchmark joins it, so the bar only rises. | you, once |
| **the budget** | `train_constraints.toml`, `league_constraints.toml`: how long every run and every league trains | you, never the agent |
| **the research** | `jobs/` (one config per experiment), the game's plug-ins (features, networks, bots), and `notes.md` (the agent's notebook: what it tried, what it learned, what is next) | the agent |

The agent's program is [the research guide](doc/research-guide.md): point the agent at it and let it go.

**One ruler, every experiment.** Every player of a study is rated on the same benchmark, in Elo, with its noise, so "better" always means stronger and progress never resets. Every run at a level of the study trains the same budget, so two ideas compare fairly, and the budgets may grow with each promotion, room for ideas that need more training.

## Quick start

**Requirements:** Python 3.11+ and [uv](https://docs.astral.sh/uv/). A CPU is enough for Connect Four.

```bash
make setup                                              # every package
make train GAME=connect_four ARGS="--run-label first"   # one run by hand: PPO against the random bot, a few minutes
make benchmark ARGS="--game connect_four training/checkpoints/first-.../last.pt"   # its rating on the benchmark
make connect-four ARGS="--red training/checkpoints/first-.../last.pt --yellow greedy"   # watch it play
```

If that works, your setup works, and you can hand the study over.

## Running the agent

Start Claude Code (or your coding agent) in the repository, in a mode that doesn't stop to ask for permissions:

```bash
claude --permission-mode auto --settings .claude/research-agent.json
```

Then give it the brief, and nothing more:

```
/loop You are the research agent for connect_four: read doc/research-guide.md and follow it.
```

It starts its own runner, trains a baseline and carries on, day and night. `/loop` lets it schedule its own next turn, timed to its jobs. Its settings, `.claude/research-agent.json`, keep its hands off the ruler and the budget.

**Watch it work:**
- `make study-report ARGS="--game connect_four"`: the plot above, and every job with its player's rating and how it was trained.
- `make queue ARGS="--game connect_four list"`: what is running and what is next.
- `research/connect_four/notes.md` and its commits: its reasoning and its code.
- `make tensorboard`: every run's training curves.

[The how-to](doc/howto.md#start-a-study-with-a-research-agent) covers running it for days on a training machine, picking it back up, and stopping it.

## Bring your own game

A game is a plug-in, a package of its own; the framework imports no game:
1. Write the rules as an environment: the moves each side may make, what each side sees, and who won.
2. Describe the game: its sides, and how a network reads a position.
3. Register it under a name.

Every command then takes the game by that name, and a study needs only its benchmark and its budgets. Connect Four's plug-in is about 600 lines, two bots and a viewer included ([how-to: add a game](doc/howto.md#add-a-game)).

| Game | |
|---|---|
| **Letters from Whitechapel** | the main game: Jack the Ripper slips through London's streets unseen while five officers hunt him from his clues. A rules engine, a pygame board, a game server and a React client ([its README](packages/env/README.md)) |
| **Connect Four** | PettingZoo's `connect_four_v3` plugged in: a symmetric game, one player for both seats, with draws ([its README](packages/connectfour/README.md)) |
| **The toy games** | a toy chase and a toy tic-tac-toe, which the framework's own tests play (`packages/toy`) |

## Design choices

- **The agent changes the recipe, never the ruler.** The benchmark and the budgets are yours, so its results stay comparable from the first job to the last.
- **Runs compare ideas; leagues build strength.** A run tests one idea against the best recipe so far, and a population league trains the winning recipe's players against each other and their exploiters, for many generations.
- **Everything is measured, nothing is taken on trust.** Every evaluated game is kept as a trace that replays move by move, and every player's rating comes with its noise.
- **Any game, the same tools.** The trainer, the league, the benchmark and the study know no game; a game brings only its rules.

**Under the hood:** PettingZoo's turn-based environments, PyTorch and PyTorch Geometric (graph networks), Tianshou's PPO with action masks, TensorBoard, and traces in Parquet. The code is a [uv](https://docs.astral.sh/uv/) workspace of small packages; [the architecture](doc/architecture.md) shows how they fit, and `make help` lists every task.

## Documentation

| Doc | What it answers |
|---|---|
| [How-to](doc/howto.md) | short recipes: set up, play, train, start a study, run a league, read results, add a bot, shaper, game or auxiliary head |
| [Research guide](doc/research-guide.md) | the research agent's program: the goal, what is fixed and what can be tried, how to read results |
| [Learning design](doc/learning-design.md) | why the training works as it does: the networks, how they learn, the warm-up, the league, how progress is judged, what gets deployed |
| [Architecture](doc/architecture.md) | how the framework is assembled: packages, layers, a run end to end, plug-in points, outputs and telemetry |
| [The benchmark](doc/benchmark.md) | a game's growing ruler: agents measured against its members, promoted when they beat it, and every agent rated |
| [The queue](doc/queue.md) | a study's board of jobs and the runners |
| [Runs](doc/runs.md) | the run config's keys, and how a run trains and ends |
| [Training manual](doc/training-manual.md) | operating a league: setting it up, running it, checking it, taking its result |
| [Imitation learning](doc/imitation-learning.md) | how a network copies a teacher, DAgger's rounds |
| [Auxiliary heads](doc/auxiliary-heads.md) | networks that also learn what their side can't see |
| [Reading a league](doc/diagnostics.md) | the measurements, the run diagnostics, and what they point to |
| [Reading a run in TensorBoard](doc/tensorboard.md) | what each chart of a training run means, which to read first and which to leave alone |
| [Telemetry](doc/telemetry.md) | game traces (what every played game records) and the probes built over them |
| [Roadmap](doc/roadmap.md) | what comes next for the framework |
| [Papers](doc/papers.md) | the papers read while designing the framework and Whitechapel's training, by topic |
| [Guidelines](doc/guidelines.md) | how code here is written: layout, naming, limits, tests, lint |

Letters from Whitechapel's own: [its README](packages/env/README.md) (the game, its packages, the story behind the project), [training its players](packages/env/doc/learning.md), and [the rulebook](packages/env/doc/Letters_From_whitechapel_rulebook.pdf).

## Contributing

Code follows [the guidelines](doc/guidelines.md); `make lint` and `make test` pass before every push.
