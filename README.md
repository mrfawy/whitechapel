<p align="center"><img src="doc/images/thoth_logo.png" alt="THOTH" width="520"></p>

# THOTH
### Autonomous Game Intelligence

**In pursuit of the ultimate player.**

THOTH is a research framework for discovering how to build stronger AI players for turn-based board games, symmetric or asymmetric.

Give it a game, and its research agent takes on the task of finding better ways to play: proposing hypotheses, designing experiments, developing features and architectures, and training players through reinforcement learning, imitation, and competitive self-play.

Every idea faces the same benchmark. Promising players earn their place in an evolving population, where opponents and exploiters expose their weaknesses. Results, diagnostics, and previous experiments guide what to investigate next.

THOTH turns game-playing AI into an ongoing process of scientific discovery: **form hypotheses, put them to the test, and let performance decide.**

<p align="center">
  <img src="doc/images/connect_four_study.png" alt="Connect Four research study showing player ratings across experiments" width="820">
</p>

*A day of Connect Four research on a laptop CPU. Across 54 jobs, the research agent progressed from a basic baseline to approximately 1,800 Elo. It developed a search bot to imitate, designed threat features, and trained through self-play and competitive leagues. Each dot represents an experimental player's rating:*

- **Orange:** Promoted players that beat the benchmark, raising the bar for subsequent experiments.
- **Grey:** Candidates that did not qualify.
- **Star:** The strongest player selected for deployment.

## How it works

THOTH separates research, training, and evaluation. The research agent decides what to investigate; the training laboratory executes experiments; and a fixed benchmark determines whether a candidate is worth keeping.

```mermaid
flowchart TB
    G["GAME"] -->|rules| T["TRAIN"]
    R["RESEARCH AGENT"] --> H["HYPOTHESIS"]
    H -->|job config| T
    T -->|player checkpoint| E["EVALUATE"]
    E -->|score vs the bar| D{"PROMOTE?"}
    D -->|Yes| P[("BENCHMARK POPULATION")]
    D -->|No| N["RESEARCH FINDINGS"]
    P -.->|raises the bar| E
    E -->|scores and ratings ± noise| N
    T -->|game traces| X["DIAGNOSE<br/>probes over game traces"]
    X -->|probe results| N
    N -->|notes| R

    style G fill:#e8e0ce,stroke:#8b754c,color:#30291e
    style R fill:#e8e0ce,stroke:#8b754c,color:#30291e
    style H fill:#e8e0ce,stroke:#8b754c,color:#30291e
    style T fill:#dce5ed,stroke:#526d83,color:#1d2c3a
    style E fill:#dce5ed,stroke:#526d83,color:#1d2c3a
    style X fill:#dce5ed,stroke:#526d83,color:#1d2c3a
    style D fill:#e3e9df,stroke:#63795c,color:#283524
    style P fill:#e3e9df,stroke:#63795c,color:#283524
    style N fill:#e8e0ce,stroke:#8b754c,color:#30291e
```

| Stage | What happens |
|---|---|
| **1. Define the game** | Plug in the rules, observations, legal actions, rewards, and board representation. |
| **2. Form a hypothesis** | The research agent identifies an opportunity and proposes an experiment: features, networks, rewards, training methods, or other ideas. |
| **3. Train a candidate** | THOTH trains a player using PPO, imitation learning, and self-play. |
| **4. Evaluate** | The candidate faces the study's benchmark. Its rating and uncertainty are recorded. |
| **5. Diagnose** | Probes over the run's game traces show how the candidate plays and where it fails. |
| **6. Promote or discard** | Players that beat the benchmark join it, making subsequent evaluations progressively harder. |
| **7. Learn and repeat** | The research agent analyzes the results, records its findings, and chooses the next experiment. |

### The study

Each game's research lives in `research/<game>/`. Three parts govern it:

| | What | Who edits it |
|---|---|---|
| **The benchmark** | `benchmark.toml`: the opponents every candidate is measured against. Successful candidates join the benchmark. | You, once |
| **The budgets** | `train_constraints.toml`, `league_constraints.toml`: training and league resource limits. | You, never the agent |
| **The research** | `jobs/`: experiment configurations; game plug-ins: features, networks, bots; `notes.md`: the agent's research notebook. | The agent |

The agent follows [the research guide](doc/research-guide.md). Give it the game and study configuration, and let it investigate.

**One benchmark, every experiment.** Every candidate is evaluated against the same evolving benchmark, with Elo ratings and uncertainty. Every experiment at a given study level receives the same training budget, keeping comparisons fair. Budgets can grow as players are promoted, allowing more demanding ideas to be tested.

## Quick start

**Requirements:** Python 3.11+ and [uv](https://docs.astral.sh/uv/). A CPU is sufficient for Connect Four.

```bash
make setup

# Train a player against the random bot
make train GAME=connect_four ARGS="--run-label first"

# Evaluate its benchmark rating
make benchmark ARGS="--game connect_four training/checkpoints/first-.../last.pt"

# Watch it play
make connect-four ARGS="--red training/checkpoints/first-.../last.pt --yellow greedy"
```

If these commands work, your environment is ready.

## Running the research agent

Start Claude Code (or another coding agent) in the repository, using a mode that permits autonomous research:

```bash
claude --permission-mode auto --settings .claude/research-agent.json
```

Give it the research brief:

```text
/loop You are the research agent for connect_four: read doc/research-guide.md and follow it.
```

The agent starts its own runner, establishes a baseline, and proceeds through experiments. `/loop` schedules subsequent research cycles around its jobs.

Its settings, `.claude/research-agent.json`, restrict access to the benchmark and training budgets.

**Watch the research:**

- `make study-report ARGS="--game connect_four"`: experiment ratings and training configurations.
- `make queue ARGS="--game connect_four list"`: running and queued jobs.
- `research/connect_four/notes.md`: research findings and proposed experiments.
- Git commits: changes made by the research agent.
- `make tensorboard`: training curves and diagnostics.
- `make oracle ARGS="--game connect_four <agent>"`: how far an agent is from perfect play, against the game's solver. Yours alone: the agent never runs it.

[The how-to](doc/howto.md#start-a-study-with-a-research-agent) explains how to run a study for extended periods, resume it, and stop it.

## Bring your own game

A game is an independent plug-in. The framework does not import or depend on any particular game's implementation.

1. Implement the game environment: rules, legal moves, observations, and terminal outcomes.
2. Describe its players and how each side's observations are represented.
3. Register the game under a name.

The trainer, league, benchmark, and research system then work through the same interface.

Connect Four's plug-in is approximately 600 lines, including two bots and a viewer. See [How to add a game](doc/howto.md#add-a-game).

### Included games

| Game | Description |
|---|---|
| **Letters from Whitechapel** | The main game. Jack the Ripper moves unseen through London's streets while five police officers hunt him using clues. Includes a rules engine, Pygame board, game server, and React client. [README](packages/env/README.md) |
| **Connect Four** | PettingZoo's `connect_four_v3`, plugged in as a symmetric game with a shared player policy for both seats. [README](packages/connectfour/README.md) |
| **Toy games** | A toy chase and toy Tic-Tac-Toe used by the framework's tests. (`packages/toy`) |

## Design principles

- **The agent changes the recipe, never the benchmark.** Evaluation rules and training budgets remain under your control.
- **Experiments discover; leagues strengthen.** Individual runs compare ideas. Competitive populations develop and test the strongest approaches against opponents and exploiters.
- **Measure before promoting.** Every candidate is evaluated against a common benchmark. Ratings include uncertainty, and played games are retained as replayable traces.
- **Game-independent by design.** The trainer, league, benchmark, and research system operate through a common game interface.

**Under the hood:** PettingZoo turn-based environments, PyTorch, PyTorch Geometric for graph networks, Tianshou PPO with action masks, TensorBoard, and Parquet game traces.

The project is organized as a [uv](https://docs.astral.sh/uv/) workspace of small packages. See [Architecture](doc/architecture.md) for how they fit together, or run `make help` for available tasks.

## Documentation

| Document | What it covers |
|---|---|
| [How-to](doc/howto.md) | Setup, playing, training, studies, leagues, bots, reward shaping, games, and auxiliary heads. |
| [Research guide](doc/research-guide.md) | The research agent's objective, what the person sets, what it may change, and its tools. |
| [Learning design](doc/learning-design.md) | Networks, learning methods, imitation, leagues, evaluation, and deployment. |
| [Architecture](doc/architecture.md) | Packages, system layers, plug-in points, execution flow, outputs, and telemetry. |
| [The benchmark](doc/benchmark.md) | Benchmark composition, promotion rules, ratings, and evaluation. |
| [The queue](doc/queue.md) | Study jobs, runners, and execution. |
| [Runs](doc/runs.md) | Run configuration, training, and termination. |
| [Training manual](doc/training-manual.md) | Operating leagues and selecting final players. |
| [Imitation learning](doc/imitation-learning.md) | Teacher policies, behavioral cloning, and DAgger. |
| [Auxiliary heads](doc/auxiliary-heads.md) | Auxiliary prediction tasks and privileged training targets. |
| [Reading a league](doc/diagnostics.md) | League measurements, diagnostics, and interpretation. |
| [TensorBoard](doc/tensorboard.md) | Training curves and their interpretation. |
| [Telemetry](doc/telemetry.md) | Game traces, recorded events, and behavioral probes. |
| [Roadmap](doc/roadmap.md) | Planned development. |
| [Papers](doc/papers.md) | Research papers informing the framework and Whitechapel training. |
| [Guidelines](doc/guidelines.md) | Code structure, conventions, testing, and linting. |

For Letters from Whitechapel, see its [README](packages/env/README.md), [training design](packages/env/doc/learning.md), and [rulebook](packages/env/doc/Letters_From_whitechapel_rulebook.pdf).

## Contributing

Follow [the development guidelines](doc/guidelines.md). Run `make lint` and `make test` before every push.
