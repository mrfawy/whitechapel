# The queue

How training work is asked for and done: whoever decides what to try (a person, or the research loop's crew) puts jobs in a queue; runners take them and run them; every job leaves a result that can be read, measured and diagnosed. Deciding *what* to try is apart from *when, where and how* it runs.

## The crew's task

Come up with ways to train, try them short (a run) or long (a league), read the results, and decide what to try next. The crew writes configs and orders the queue; it never starts, places or watches a process. The ruler it decides by is the [benchmark](benchmark.md).

## The pieces

| Piece | Its one job |
|---|---|
| **the queue** | the jobs and their state, in a SQLite database (`training/queue.sqlite`, through SQLAlchemy, one model per file) |
| **a job** | a run config or a league config, exactly as written for `make train` or `make league`, with a priority |
| **runners** | each takes the highest-priority job that can start, runs it, records its result, and takes the next; several may share a queue |
| **a result** | the job's folder, `training/runs/<label>/` for a run or `training/leagues/<name>/` for a league: what the job produced, as today |

## A job's life

```
waiting ──► running ──► done
   ▲           │
   └───────────┴──► failed (its error kept)
```

- **Added** with a priority (default 0); a label (a run's `run-label`, a league's `name`) is its identity: a second job with the same label is refused.
- **Waiting** jobs may be promoted, demoted or removed. A runner always takes the highest priority first, then the oldest.
- **A job that starts from another job's agent** (`start = "training/runs/<label>/last.pt"`, or a league side's `base`) waits until that job is done; so a warm-up and the PPO run after it are two jobs added together.
- **Running**: claimed by one runner, atomically, so two runners never take the same job. A runner that dies leaves its job to be returned to waiting (`queue release`), and the job starts again.
- **Done** or **failed**: the decisions it trained are recorded, so the queue knows what has been spent.

## What a result holds

Everything a run or a league leaves today, in its folder, read with the tools that read it now:

| To know | Read |
|---|---|
| how it learned | its evaluations: the run's records (in its checkpoints) and its TensorBoard curves |
| how good its agent is | `benchmark training/runs/<label>/last.pt` (measured when asked, kept beside the agent) |
| why it did what it did | its traces (`traces training/runs/<label>`) and probes over them (`probe <probe> training/runs/<label>`) |
| a league's progress | its status, report and picks (`make league-status`, `report/`, `deploy/`) |

`queue show <job>` gathers them for one job: its state, config, decisions spent, its evaluations in brief, its benchmark score if measured, and where its traces and probe results are.

## Commands

```
uv run queue add <config> [<config> ...] [--priority <p>]   # jobs, in order
uv run queue list                                          # every job: label, state, priority, decisions, its agent's benchmark score if measured
uv run queue show <job>
uv run queue promote <job> | demote <job> | remove <job>
uv run queue release <job>                                 # a running job whose runner died, back to waiting
uv run runner [--parallel <n>]                             # take jobs until the queue has none that can start
```

`make queue ...` and `make runner` do the same, and `make remote-runner` starts a runner on the training machine.

## What it replaces

**Selectors.** A comparison is a group of jobs that differ in one thing (related labels: `police-shapers-none`, `police-shapers-pursuit`, `police-shapers-formation`), added together and measured with the benchmark; the queue keeps every job, its state and its result. Who runs an experiment keeps its why (the hypothesis, what was concluded): a person in their notes, the research loop's crew in its own record. With the queue built:

- the `selection` package, the `SELECTORS` registry and its `thoth.selectors` entry-point group, `make select` and `make remote-select`, and `doc/selectors.md` go; its run-config reference becomes `doc/runs.md`;
- `police-shapers-1` and `police-networks-1` become folders of plain run configs, one per candidate; `police-networks-1`'s warm-ups become imitate jobs, and its PPO jobs start from their agents.

**A run's folder named by its start time.** A run's folder is its label, `training/runs/<label>/`, so another job can name its agent before it exists and a job is never run twice.

`make train` still runs one config at once, outside the queue; `make league` the same for a league.

## Later

- Runners on other machines (a GPU machine, a notebook session): the queue shared beyond one machine.
- A run that resumes from its last evaluation, so a released job continues instead of starting again.
- A budget the queue enforces: no job starts once the loop's total is spent.
