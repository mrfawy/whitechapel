# The queue

How training work is asked for and done: whoever decides what to try (a person, or the research loop's crew) puts jobs in a queue; runners take them and run them; every job leaves a result that can be read, measured and diagnosed. Deciding *what* to try is apart from *when, where and how* it runs. How to use it to decide what to train next is in [the research guide](research-guide.md).

## The pieces

| Piece | Its one job |
|---|---|
| **the queue** | the jobs and their state, in a SQLite database (`training/queue.sqlite`, through SQLAlchemy, one model per file) |
| **a job** | a run config or a league config, exactly as written for `make train` or `make league`, with a priority. The research loop's crew adds runs; a person adds leagues |
| **runners** | each takes the highest-priority job that can start, runs it, records its result, and takes the next; several may share a queue |
| **a result** | the job's folder, `training/runs/<label>/` for a run or `training/leagues/<name>/` for a league: what the job produced, as today |
| **the log** | every finished job of the research loop: its population, the recipe it started from, what it changed, the git commit it ran on, its agent's benchmark score with noise, the difference from the kept best, kept or discarded |
| **the keep rule** | a script run when a crew job finishes: its agent measured on the benchmark, kept if its score exceeds its population's kept best beyond the difference's noise, else discarded; a kept agent becomes its population's kept best |
| **the outer loop** | a script with its rules in the game's harness: it adds a league job when a population's kept best stops improving, keeps the league's pick by the same rule, and proposes benchmark promotions for a person to approve ([research guide](research-guide.md#the-outer-loop)) |

## A job's life

```
waiting ──► running ──► done
   ▲           │
   └───────────┴──► failed (its error kept)
```

- **Added** with a priority (default 0); a label (a run's `run-label`, a league's `name`) is its identity: a second job with the same label is refused. A crew job whose run length (`budget`, `patience`, `eval-every`, `eval-games`) differs from the game's harness is refused, and the job records the git commit it is added on.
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

## A league job

One job: a runner runs the whole league, as `make league` does (its generations, its runs in its own workers, its matches and picks), up to its number of generations. Its cost is declared before it starts: its generations times one generation's budget (its roles' run budgets summed). A released league job resumes at the generation it reached, as a league does.

## Commands

```
uv run queue add <config> [<config> ...] [--priority <p>]   # jobs, in order
uv run queue list                                          # every job: label, state, priority, decisions, its agent's benchmark score if measured
uv run queue show <job>
uv run queue log [<population>]                            # the research loop's attempts: kept or discarded, their scores and changes
uv run queue promote <job> | demote <job> | remove <job>
uv run queue release <job>                                 # a running job whose runner died, back to waiting
uv run queue stop <job>                                    # end a running job cleanly (a run at its next evaluation, a league after its current generation), done with what it produced
uv run runner [--parallel <n>]                             # take jobs until the queue has none that can start
```

`make queue ...` and `make runner` do the same, and `make remote-runner` starts a runner on the training machine.

## What it replaces

**Selectors.** A comparison is a group of jobs that differ in one thing (related labels: `police-shapers-none`, `police-shapers-pursuit`, `police-shapers-formation`), added together and measured with the benchmark; the queue keeps every job, its state and its result. Who runs an experiment keeps its why (the hypothesis, what was concluded): a person in their notes, the research loop's crew in its own record. With the queue built:

- the `selection` package, the `SELECTORS` registry and its `thoth.selectors` entry-point group, `make select` and `make remote-select`, and `doc/selectors.md` go; its run-config reference becomes `doc/runs.md`;
- the two selections' configs (`police-shapers-1`, `police-networks-1`) go with them; their experiments, if run again, are plain run configs added as jobs.

**A run's folder named by its start time.** A run's folder is its label, `training/runs/<label>/`, so another job can name its agent before it exists and a job is never run twice.

`make train` still runs one config at once, outside the queue; `make league` the same for a league.

## Later

- Runners on other machines (a GPU machine, a notebook session): the queue shared beyond one machine.
- A run that resumes from its last evaluation, so a released job continues instead of starting again.
- A budget the queue enforces: no job starts once the loop's total is spent.
- A league that adds its generations' runs to the queue as jobs, so they spread over every runner, instead of running them in its own workers.
