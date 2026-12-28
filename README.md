<p align="center"><img src="doc/images/thoth_logo.png" alt="THOTH" width="520"></p>

# THOTH

THOTH is a framework to train agents in two-sided, turn-based games, symmetric or not, with or without draws. A game is a plug-in: its own package, which describes the game through the framework's protocols and registers it, and the framework trains both its sides by PPO and imitation, runs self-play leagues, records every evaluated game as a trace, and runs a study per game (a queue of jobs, runners that take them, a fixed benchmark that measures every agent, and a report of its progress), which a research agent can drive on its own, without importing any game. Its main game is **Letters from Whitechapel** (Jack against the police), with its rules engine, a pygame board, a game server and a React client; **Connect Four** shows how an existing PettingZoo game plugs in; and the **toy games** are small games the framework's own tests play.

### Technologies
- Games: PettingZoo's turn-based (AEC) environments, through the framework's `TurnBasedEnv`
- Learning: PyTorch and PyTorch Geometric (graph networks), Tianshou (masked PPO), TensorBoard
- Traces: Parquet (pyarrow)

### Games
| Game | Package | |
|---|---|---|
| **Letters from Whitechapel** (Jack against the police) | `whitechapel` (`packages/env`, `play`, `ui`, `api`, `web`) | the main game: its rules engine, a pygame board, a game server and a React client ([its README](packages/env/README.md)) |
| **Connect Four** | `connectfour` (`packages/connectfour`) | PettingZoo's `connect_four_v3` as a plug-in: a symmetric game (one player for both seats) that can end in a draw, its bots and a viewer on PettingZoo's own board (`make connect-four`) ([its README](packages/connectfour/README.md)) |
| **The toy games** | `toychase` (`packages/toy`) | small games the framework's own tests play: the toy chase, and a toy tic-tac-toe (symmetric, with draws) |

### Getting started
The Python code is a [uv](https://docs.astral.sh/uv/) workspace (Python 3.11 or later): one package per job under `packages/`. The framework's packages are in the `thoth` namespace (`thoth.core`, `thoth.train`, ...), and each game is in its own: Whitechapel's in `whitechapel` (`whitechapel.env`, `whitechapel.play`, ...), Connect Four in `connectfour`, the toy games in `toychase`. [`doc/architecture.md`](doc/architecture.md) shows how they fit.

```bash
make setup        # every package (CPU torch included) and the React client's dependencies
make test-fast    # the tests without the slow ones (make test: all of them; make lint: the checks)
make play         # Letters from Whitechapel on its pygame board: watch, or get suggestions at a physical board
make train GAME=connect_four   # one training run (research/<game>/train.toml: a game's study settings)
make queue ARGS="--game <game> add <run config>"  # asks for work: puts a job (a run or league config) on the study's board; runs nothing
make runner ARGS="--game <game>"   # does the work: takes each waiting job as a slot frees, runs it under the constraints (research/<game>/)
make queue ARGS="--game <game> list"              # the board: what is done, running and waiting
make benchmark ARGS="--game <game> <agent>"   # an agent's score against the benchmark's mix
make study-report ARGS="--game <game>"        # the study's progress: every job's agents on the benchmark, a plot
make league GAME=whitechapel   # the self-play league, each side from its base (research/<game>/league.toml)
make tensorboard  # training curves at http://localhost:6006
make help         # every task
```

Each game's study settings are in `research/<game>/`: its example run and league (`train.toml`, `league.toml`), its benchmark (`benchmark.toml`), its study's constraints, and the research agent's jobs (`jobs/`) and notes (`notes.md`). The training commands take them by the game's name (`GAME=<game>`, or another file with `CONFIG=<file>`), the play commands read their package's `config/<command>.toml`, and `ARGS` adds flags for one run (`ARGS=--help` lists them). What they produce goes to `training/`.

### Connect Four, from the engine to a strong player
Connect Four is the quickest game to see the whole framework on: a run takes minutes on a laptop's CPU.

1. **One run, by hand:** `make train GAME=connect_four ARGS="--run-label first"` trains a small network by PPO against the random bot, evaluating it against random and greedy as it goes; its checkpoints and traces are in `training/checkpoints/first-.../`.
2. **Its score:** `make benchmark ARGS="--game connect_four training/checkpoints/first-.../last.pt"` measures it on Connect Four's benchmark (`research/connect_four/benchmark.toml`): its win rate against the benchmark's members, each weighted by how hard it is for the best, with its noise. Every agent of every study is compared on that one ruler.
3. **Watch it play:** `make connect-four ARGS="--red training/checkpoints/first-.../last.pt --yellow greedy"`.
4. **A study:** put run configs in the game's queue and let a runner take them ([how-to: start a study](doc/howto.md#start-a-study)). The study's constraints (`research/connect_four/`) fix every run's budget, so runs compare fairly; `make study-report ARGS="--game connect_four"` shows how its agents fare.
5. **Leagues and promotions:** once single runs beat the benchmark's mix, a self-play league from the best agent trains stronger ones, and promoting them makes the mix harder ([the benchmark](doc/benchmark.md)), so there is always a stronger player to beat.

### Start a research agent
Steps 4 and 5 are what a research agent does on its own, without stopping: a coding agent (Claude Code, for one) that forms hypotheses, writes plug-ins (a representation, a network, a shaper), queues runs and leagues, measures their agents and keeps what plays better. Its program, tools and limits are in [the research guide](doc/research-guide.md). To start one on a game (here Connect Four):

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
   A session alone stops at the end of its turn and waits for someone to type; `/loop` with no interval has the agent schedule its own next turn, timed to its jobs, so it carries on for days. It reads the guide, runs a baseline, and goes on from there. Started again later the same way (`claude --continue --permission-mode auto --settings .claude/research-agent.json`, then the same `/loop` line), it picks up from its scratchboard, `research/connect_four/notes.md`, which it commits on `research` as it goes.
4. **Follow it:** `make study-report ARGS="--game connect_four"` writes its progress to `training/research/connect_four/report/` (every job with its type and its agents' ratings and scores, the best agent (the benchmark's best member, the hardest to beat), its network and how it was trained a step a job from the baseline, the promotions, each job's config, and a plot of the ratings by job, with the latest version's mix below: [how to read it](doc/benchmark.md)); `make queue ARGS="--game connect_four list"` shows what runs and waits; its commits on `research` are its plug-ins, job configs and notes; `tmux attach -t research-agent` shows it at work.
5. **Stop it:** end its session (`tmux kill-session -t research-agent`), stop each job still running cleanly (`make queue ARGS="--game connect_four cancel <job>"`: it ends done, with what it produced), and once none runs, the runner (`tmux kill-session -t runner`).

### Documentation

| Doc | What it answers |
|---|---|
| [Learning design](doc/learning-design.md) | why the training works as it does: the networks, how they learn, the warm-up, the league, how progress is judged, what gets deployed |
| [Roadmap](doc/roadmap.md) | what comes next for the framework, and its long-term directions |
| [Architecture](doc/architecture.md) | how the framework is assembled: packages, layers, a run end to end, plug-in points, outputs and telemetry |
| [How-to](doc/howto.md) | short recipes: set up, play, train, start a study, run a league, read results, add a bot, shaper, game or auxiliary head |
| [Runs](doc/runs.md) | the run config's keys, and how a run trains and ends |
| [Research guide](doc/research-guide.md) | for the research loop: the goal, what is fixed and what can be tried, how to read results |
| [The queue](doc/queue.md) | a study's board of jobs and the runners |
| [The benchmark](doc/benchmark.md) | a game's growing ruler: agents measured against its members, each weighted by how hard it is for the best, promoted when they beat it, and every agent rated |
| [Training manual](doc/training-manual.md) | operating a league: setting it up, running it on the training machine, checking it, taking its result |
| [Imitation learning](doc/imitation-learning.md) | how a network copies a teacher, DAgger's rounds |
| [Auxiliary heads](doc/auxiliary-heads.md) | networks that also learn what their side can't see |
| [Reading a league](doc/diagnostics.md) | the measurements, the run diagnostics, and what they point to |
| [Reading a run in TensorBoard](doc/tensorboard.md) | what each chart of a training run means, which to read first and which to leave alone |
| [Telemetry](doc/telemetry.md) | the design for game traces (what every played game records) and probes built over them |
| [Papers](doc/papers.md) | the papers read while designing the framework and Whitechapel's training, by topic |
| [Guidelines](doc/guidelines.md) | how code here is written: layout, naming, limits, tests, lint |

Letters from Whitechapel's own: [its README](packages/env/README.md) (the game, its packages, the story behind the project), [training its players](packages/env/doc/learning.md) (what each side sees and does, its rewards and bots, its clients, and where its training stands: start at "Where it stands"), [when a side stops learning](packages/env/doc/stalled-learning.md) (what was measured, the causes still open, what to try next), and [the rulebook](packages/env/doc/Letters_From_whitechapel_rulebook.pdf).

### Using the game or the trainer in another project
The packages install on their own from this repository (uv's `git` sources with a `subdirectory`, e.g. `packages/env`); a package needs the workspace packages it depends on (`thoth-*`, `whitechapel-*`), from the same commit:
- **the game alone:** `whitechapel-env` with `thoth-core` and `thoth-telemetry` (the probe framework its own probes plug into), no torch. `whitechapel.env.rl.env.WhitechapelEnv` is a PettingZoo AEC environment ([`packages/env/README.md`](packages/env/README.md)).
- **the trainer on another game:** `thoth-train` trains any game that implements `thoth.core.game.Game` and registers it under the `thoth.games` entry points; a run config names it by that name (`game = "<name>"`). [How-to](doc/howto.md#add-a-game).
- **the trained players:** `thoth-agents` loads a checkpoint as a policy of its game ([`packages/agents/README.md`](packages/agents/README.md)).
- **games' traces:** `thoth-telemetry` with `thoth-core`, no torch: reads a run's evaluation traces and replays their games, and holds the probe framework ([`packages/telemetry/README.md`](packages/telemetry/README.md)).
- **probes over traces:** `thoth-probes` with `thoth-agents`, `thoth-telemetry` and `thoth-core`: the `probe` command and the probes that ask networks ([`packages/probes/README.md`](packages/probes/README.md)).

`make test-env` tests core, the games and telemetry the way another project gets them: alone, without torch, with the newest dependencies they allow (CI runs it on Python 3.11 to 3.13).

### Contributing
Code follows [`doc/guidelines.md`](doc/guidelines.md). `make lint` and `make test` pass before every push.
