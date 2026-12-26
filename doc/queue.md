# The queue

How training work is asked for and done: whoever decides what to try (a person, or the research loop's crew) puts jobs in a game's queue; runners take them and run them; every job leaves a result that can be read, measured and diagnosed. Deciding *what* to try is apart from *when, where and how* it runs. How to use it to decide what to train next is in [the research guide](research-guide.md). Its code is the `research` package (`thoth.research`).

## The pieces

There is **one study per game**: its constraints, `packages/research/config/<game>/` (`train_constraints.toml` over its run jobs, `league_constraints.toml` over its league jobs: [research guide](research-guide.md#the-constraints)), and its outputs, `training/research/<game>/`.

| Piece | Its one job |
|---|---|
| **the queue** | the study's jobs and their state, in a SQLite database (`training/research/<game>/queue.sqlite`, through SQLAlchemy, one model per file: `research/models/`) |
| **a job** | a run config or a league config, exactly as written for `make train` or `make league`, with a few words on what it tries (`--description`) and the git commit it was added on. A run job runs with its config overlaid by the study's constraints, and that overlaid config is what it records: the config its results came from. The research loop's crew adds runs; a person adds leagues |
| **runners** | each takes the first job on the board that can start, runs it in a process of its own, records its result, and takes the next; several may share a queue |
| **a result** | the job's folder, `training/research/<game>/runs/<label>/` for a run or `training/research/<game>/leagues/<name>/` for a league: what the job produced, as `make train` and `make league` leave it, and its process's console output (`job.log`) |
| **the log** | every judged attempt of the study, in the same database: its population, the job (with the recipe it started from, what it changed and its commit), its agent's benchmark score with noise, the difference from the kept best with noise, kept or discarded |
| **the keep rule** | a script the runner applies to every done job: its agents measured on the benchmark, each kept if its score exceeds its population's kept best beyond the difference's noise (a population's first: kept), else discarded; a kept agent becomes its population's kept best |
| **after a league** | the one scripted step after a job: when a league job ends, its picks go to the benchmark's showdown as challenger candidates (`benchmark promote`), joining the active pool if they rank among the best ([research guide](research-guide.md#after-a-league)) |

## A job's life

```
waiting ──► running ──► done
   ▲           │
   └───────────┴──► failed (its error kept)
```

- **Added** to the end of the board; a label (a run's `run-label`, a league's `name`) is its identity: a second job with the same label is refused, and so are a run without a `run-label` and a label whose folder an earlier job left (after `queue clear`). The job records the git commit it is added on, and whether the tree had changes (on the training machine, which has no git, the commit `make remote-push` sent). Its declared cost is a run's budget (under the constraints), or a league's.
- **Waiting** jobs are taken in the board's order; `queue next` moves one to the front, `queue cancel` removes it (not one another job waits for).
- **A job that names another job's agent** anywhere in its config (`start = "training/research/<game>/runs/<label>/last.pt"`, a league side's `base`, an opponent) waits until that job is done; so a warm-up and the PPO run after it are two jobs added together. A job that names a label the queue hasn't got is refused.
- **Running**: claimed by one runner, atomically (one conditional update of its row), so two runners never take the same job. Its config is overlaid by the constraints of its kind as they are when it starts, and it records that config. A job whose runner's process is gone is returned to waiting by the next runner that starts, and it starts again. `queue cancel` on a running job stops it cleanly: a run at its next evaluation, an imitation before its next round, a league after its current generation, done with what it produced, and judged as any done job (`train/stop_flag.py`: a file `stop` in its folder).
- **Cleared**: `queue clear` takes every job and every attempt off the board and out of the log at once, refused while a job runs; their folders stay (a promotion may have put an agent of one in the benchmark's pool). For when the constraints change: an old job is an old job.
- **Done** or **failed**: the decisions it trained are recorded (a run's: its last evaluation's; a league's: the generations it finished times one generation's budget), so the queue knows what has been spent. A failed job keeps the end of its log as its error; the jobs that wait for it never start.

## What a result holds

Everything a run or a league leaves, in its folder, read with the tools that read it:

| To know | Read |
|---|---|
| how it learned | its evaluations: the run's records (in its checkpoints) and its TensorBoard curves |
| how good its agent is | `queue list` and `queue log`, or `benchmark --game <game> training/research/<game>/runs/<label>/last.pt` (measured once per pool, kept beside the agent) |
| why it did what it did | its traces (`traces training/research/<game>/runs/<label>/traces`) and probes over them (`probe <probe> training/research/<game>/runs/<label>`) |
| a league's progress | its folder's `report/` (the progress plots, `summary.txt`) and `deploy/pick.txt`; `queue show <job>` gives its generations and picks |

`queue show <job>` gathers them for one job: its state, where it came from, decisions spent, its evaluations in brief (a league: its generations and its picks), its benchmark scores if measured, where its traces are and how to probe them, a failure's error, and its config.

## A league job

One job: a runner runs the whole league, as `make league` does (its generations, its runs in its own workers, its matches and picks), up to its number of generations. Its cost is declared before it starts: its generations times one generation's budget (each population's main's run budget and its exploiters'). A league job returned to waiting resumes at the generation it reached, as a league does. Its picks (`deploy/<side>.pt`) are judged by the keep rule like a run's agent.

## Commands

```
uv run queue --game <game> add <config> [<config> ...] [--description "<text>"]   # on the board, after what's there
uv run queue --game <game> next <job>                 # a waiting job to the front
uv run queue --game <game> cancel <job>               # a waiting job removed; a running one stopped cleanly, done with what it produced
uv run queue --game <game> list                       # what's running, what's waiting (in order), what's done, with their agents' scores if measured
uv run queue --game <game> show <job>
uv run queue --game <game> log [<population>]         # the attempts: kept or discarded, their scores and descriptions
uv run queue --game <game> clear                      # every job and attempt gone (none running); their folders stay
uv run runner --game <game> [--parallel <n>] [--workers <n>]   # take jobs until the board has none that can start
```

`make queue ARGS="..."` and `make runner ARGS="..."` do the same; `make remote-queue` and `make remote-runner` act on the training machine's queue (the runner in tmux session `runner`), and `make remote-pull` copies `training/research/` back. A runner runs `--parallel` jobs at a time, each in a process of its own, and measures agents on the benchmark in `--workers` processes; it logs to `training/research/<game>/runner.log`, and ends once nothing runs and no job can start.

## Comparisons

A comparison is a group of jobs that differ in one thing (related labels: `police-shapers-none`, `police-shapers-pursuit`, `police-shapers-formation`), added together with one seed and measured with the benchmark; the queue keeps every job, its state and its result. Who runs an experiment keeps its why (the hypothesis, what was concluded): a person in their notes, the research loop's crew in its own record.

A study's run's folder is its label, `training/research/<game>/runs/<label>/`, so another job can name its agent before it exists and a job is never run twice. `make train` still runs one config at once, outside the queue, into `training/checkpoints/<run>/`, judged by no one; `make league` the same for a league.

## Later

- Runners on other machines (a GPU machine, a notebook session): the queue shared beyond one machine.
- A run that resumes from its last evaluation, so a job returned to waiting continues instead of starting again.
- A budget the queue enforces: no job starts once the loop's total is spent (today `queue list` shows what is spent of it).
- A league that adds its generations' runs to the queue as jobs, so they spread over every runner, instead of running them in its own workers.
