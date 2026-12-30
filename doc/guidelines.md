# Code guidelines

How code in this repository is written. Every change follows them, so the code stays as organised as it is now. The rules apply to the Python packages under `packages/` and the integration tests in `tests/`; the React client (`packages/web`) has its own conventions.

## Before pushing

- `make lint` gives 0 errors and 0 warnings (ruff lint and format, pyright, xenon).
- `make test` passes (`make test-fast` while working; CI runs both lint and tests on every pull request).
- `make test-env` passes when a change touches `core`, `env`, `connectfour` or `telemetry`: each runs with only its own dependencies, without torch or the trainer (CI runs it on Python 3.11 to 3.13).
- Work happens on a feature branch, merged into `dev` through a pull request.

## Layout

- **A uv workspace of small packages, one job each**, under `packages/<name>/`: its `pyproject.toml`, its code under `src/`, its tests in `tests/`, and the settings of its own commands in `config/<command>.toml` (only its own: nothing collects every package's settings in one place). What is set for a game's training is not a package's: it is the game's **study settings**, all in `research/<game>/` at the root, by the game's registered name (its example run and league configs, `train.toml` and `league.toml`; its benchmark, `benchmark.toml`; its study's constraints; the research agent's jobs, `jobs/`, and its notes, `notes.md`), which the framework finds by the game's name alone. They share one lock and one configuration (the root `pyproject.toml`), and come in two kinds of namespace:
  - **the framework, `thoth`**: the packages that train any two-sided, turn-based game and import none. Their code is in `src/thoth/<name>/`, their distributions are `thoth-<name>`, and `thoth` is a namespace package (no `src/thoth/__init__.py`).
  - **each game, its own**: a game is a plug-in, its packages in a namespace of their own, registering into the framework's entry-point groups (`thoth.games`, `thoth.policies`, `thoth.probes`, ...). Whitechapel's are in the namespace `whitechapel` (code in `src/whitechapel/<name>/`, no `src/whitechapel/__init__.py`, distributions `whitechapel-<name>`); the toy chase is the package `toychase` (`src/toychase/`, distribution `toy-chase`).

  | Package | Imported as | Its job |
  |---|---|---|
  | `core` | `thoth.core` | the protocols the game, the networks and the trainer share (`Game`, `Side`, `Policy`, ...) and helpers with no game in them |
  | `telemetry` | `thoth.telemetry` | what played games leave behind: their traces, recorded around a game's environment, saved in Parquet and replayed; and the probe framework (`Probe`, `PROBES`, `ProbeResult`, `ProbeContext`), without torch |
  | `agents` | `thoth.agents` | the networks, their checkpoints, a checkpoint as a policy |
  | `probes` | `thoth.probes` | the `probe` command, its context (checkpoints made into players) and the game-agnostic probes over traces |
  | `train` | `thoth.train` | the trainer: runs (ppo and imitate: a warm-up is one), the league, the benchmark, and the tasks around them (`tasks/`) |
  | `research` | `thoth.research` | the research loop's tools: a study per game, its constraints, its queue and runners |
  | `env` | `whitechapel.env` | Whitechapel: the engine (`components/`, `events/`, `commands/`, `fsm/`, `game.py`), its board data (`board/`), its PettingZoo environment (`rl/`) and its own probes (`rl/probes/`) |
  | `play` | `whitechapel.play` | Whitechapel's play sessions: a game with a seat per side, the one engine every client drives |
  | `ui` | `whitechapel.ui` | Whitechapel's pygame board, with the images it draws (`images/`) |
  | `api` | `whitechapel.api` | Whitechapel's game server for the web client (Flask-SocketIO, `app.py`) |
  | `toy` | `toychase` | the toy games for the framework's tests: the toy chase, a game that implements `Game` in full, and a toy tic-tac-toe (symmetric, with draws); a development member nothing depends on |
| `connectfour` | `connectfour` | Connect Four: PettingZoo's `connect_four_v3` adapted as a symmetric game, its bots and its viewer |

- **A docstring cites a file by its package and its path inside its namespace**: `env/rl/encoding.py` is `packages/env/src/whitechapel/env/rl/encoding.py`, `core/registry.py` is `packages/core/src/thoth/core/registry.py`, and `toy/toy_graph.py` is `packages/toy/src/toychase/toy_graph.py`. Run outputs are cited from the root (`training/leagues/<name>/`).
- **One class per file**, the file named after the class in snake_case (`IllegalCommandError` lives in `env/fsm/illegal_command_error.py`). Dataclasses, enums, protocols and config classes count as classes. The exception: the engine's catalog files (`env/events/*_events.py`, `env/commands/*_commands.py`) group their many small events and commands.
- **Within a package, modules with one job each.** When a file grows a second responsibility, split it; when a package grows a second job, it becomes another package.
- **A package imports only what its `pyproject.toml` lists**, and the dependencies go one way:
  - `core` depends on no other package.
  - `agents` and `telemetry` depend on `core` only; `probes` on `agents`, `telemetry` and `core`; `train` on `agents`, `probes`, `telemetry` and `core`; `research` on `train`, `agents`, `telemetry` and `core`.
  - **The framework imports no game.** No module of `core`, `telemetry`, `agents`, `probes`, `train` or `research` imports `whitechapel`, `connectfour` or `toychase` (checked by `tests/test_framework_imports_no_game.py`, which reads their imports); their tests play the toy chase.
  - **The engine stands alone:** `env` depends on `core` and `telemetry` (the probe framework its own probes plug into), so the game and its environment run without torch, a client or the trainer.
  - `play` depends on `env` and `core`, and takes its policies ready made.
  - `connectfour` depends on `core` and `telemetry`; `agents` is its optional `networks` extra, which only its viewer's checkpoints need, so the game runs without torch.
  - `ui` and `api` present: `ui` depends on `play`, `env`, `agents`, `telemetry` and `core`; `api` on `play` and `env`. Presentation (JSON for the web client, colours, labels) lives in the package that presents; what every client shows alike (the officers' colours, the labels) is in `play`.
- **The trainer and the networks know no game.** `train`, `research`, `agents` and `probes` reach a game only through `core`: the protocols (`Game`, `Side`, `Policy`, `RewardSettings`, and `GraphSpec` for graph networks: Whitechapel's graph is `env/rl/graph.py`), and `TurnBasedEnv`, the base of every game's environment, which writes the PettingZoo bookkeeping, the rewards and the keys of `core/observation_keys.py` once, so a game says only its rules. A game's package names its modules in the framework's entry-point groups in its `pyproject.toml`, one per kind (`thoth.games`, `thoth.policies`, `thoth.probes`; `core/registry.py`), and those modules' classes register themselves (`@GAMES.register` under the game's `name`, `@POLICIES.register` for its bots). Every training command names its game (`--game`, the `game` key of its config). A Whitechapel fact the trainer needs (a metric, how its warm-up records) is a `Game` method, not a literal in `train`. Scripted policies register themselves by side and name (`core/policy_registry.py`), and which ones a league copies, plays or measures against is in its config (each side's teacher, pool and benchmark), never in `train`.
- **Tests mirror the source layout** (`env/components/graph/board.py` is tested in `packages/env/tests/components/graph/`).
- **The framework's tests play the toy chase** (`toychase`), never Whitechapel, and Whitechapel's tests use neither `train` nor `agents`; the few tests that check them together are in `tests/integration/` at the root.
- **No programs embedded in strings** (no Python source passed to `python -c`, no SQL text). A script is its own file (tests run theirs from `packages/train/tests/scripts/`).

## Naming

- camelCase for functions, methods, variables and dataclass/config fields; PascalCase for classes; UPPER_CASE for module constants; **snake_case for every file and module name**.
- Names a library dictates stay as they are: the PettingZoo/gymnasium API, checkpoint keys.
- Names are words, not abbreviations: no one-letter variables or module aliases outside short loops and comprehensions (`belief`, `encoding`, not `bt`, `enc`): a reader shouldn't have to look up what a name stands for.
  The one exception is the tensor code of the graph networks (`agents/networks/gnn/`), which keeps the notation of the papers it implements (`h` for the node states, `A` for the adjacency, `B`, `N` and `H` for the batch, node and hidden sizes), so that it reads against them.
- **A function that answers is named for its answer** (`standings()`, `hardestToBeat()`, `kinds()`), **one that acts for its act** (`writeReport()`, `export()`), and a predicate reads as a statement (`exploited()`, `isLastNight()`): the call then reads as what it gives or does.
- **A boolean says what is true** (`activeOnly`, `singleNight`), never its negation (`notDone`), so a condition never reads as a double negative.

## Readability and maintainability

Code here is read far more often than it is written, so it is written for its next reader: a function's flow visible at a glance, every name saying what it holds, nothing to decode ("Readability counts", PEP 20).

### Limits

- **Every function and class stays within these limits, checked by `make lint`.** A limit is a ceiling, not a target: most functions here have a complexity of 5 or less.

  | What | Limit | Checked by | Why |
  |---|---|---|---|
  | cyclomatic complexity of a function | 10 | xenon (`--max-absolute B`) | McCabe's limit: above it a function has more paths than a reader keeps in mind or a test covers |
  | statements in a function | 30 | ruff `PLR0915` | about 40 lines, the length at which Google's guide says to split a function |
  | arguments (`self` not counted) | 5 | ruff `PLR0913` | values that travel together are a type: a frozen dataclass |
  | local variables | 15 | ruff `PLR0914` | each one is state to keep in mind; more is a function with several steps |
  | return statements | 6 | ruff `PLR0911` | more exits are a dispatch: a table, or a method per case |
  | nested blocks in a function | 3 | ruff `PLR1702` | "flat is better than nested" (PEP 20): guard clauses and helpers instead |
  | operands of one `and`/`or` condition | 3 | ruff `PLR0916` | a longer condition is a named predicate |
  | public methods of a class | 20 | ruff `PLR0904` | more is a class with several jobs |

- **Complexity counts every decision**: each `if`, loop, `except`, `and`/`or`, conditional expression and comprehension clause adds one (radon's count, which xenon checks). A line of nested comprehensions and conditional expressions is as complex as the `if`s it replaces; ruff's mccabe rule (`C901`) counts none of those, so it isn't selected, and neither is `PLR0912` (branches), which counts a subset. `assert`s don't count (`--no-assert`): a test's checks aren't decisions.
- **No grade for modules or averages**: a module is held to its functions' limit, and an average hides the one complex function among many small ones. Radon's maintainability index is not checked either: its formula was fitted to 1990s code and averages the same way.

### Function shape

- **A function does one thing, at one level of detail.** Its body reads as steps of the same size; a step that needs a comment to say what it does is a function named after the comment (Fowler's Extract Function).
- **Split by meaning, not to pass a limit.** Helpers that hand the same group of values to each other show a missing dataclass or class; `_part1()` and `_part2()` aren't a split.
- **Guard clauses first**: the cases that end the work return early, and the main path runs unindented.
- **Expressions stay simple**: a comprehension has one `for` and at most one `if`, a conditional expression never holds another, and a lambda is one short expression (a `key=`). Anything more is a named function or a loop (Google's guide, 2.7 and 2.10).
- **Flags are keyword-only** (ruff `FBT`): `players(activeOnly=False)` says at the call what `players(False)` hides.

### Shortcuts not taken

- **No special case for one caller.** A condition on a particular name, game, side or run (`if name == "fast3"`, `if side is Side.jack` in code that serves both sides) is a fact in the wrong place: it becomes data, a config key, a `Game` method or a field of the thing it describes ("Special cases aren't special enough to break the rules", PEP 20).
- **No flag that switches a function's job.** A boolean that picks between two behaviours makes two functions; a boolean that tunes one behaviour is fine, and keyword-only.
- **No duplicated logic.** Within a package, a second copy becomes one function or one table. Across packages, the shared piece moves down to a package both may import (often `core`); when none fits the layout, the copy stays, because a dependency against the layout costs more than a copy.
- **No magic numbers.** A number or string with a meaning has a name: a module constant, a class attribute next to what it tunes (`HeuristicPolice.arrestAt`), or a config field when a run may change it. 0, 1 and a test's expected values aren't magic (checked in review: ruff's `PLR2004` would flag every expected value in the tests).
- **No temporary code.** No `TODO`, `FIXME` or `HACK` (ruff `FIX`) and no commented-out code (ruff `ERA`): what's unfinished is an issue, and what's removed is in git. A workaround that stays is part of the design, and its comment says why.
- **No hidden coupling.** Two places that must change together share one definition (One source of truth); an order of calls that matters is enforced by the code (a state machine, a context manager), not by a comment; no module or test reads another class's private names (ruff `SLF001`): what a caller needs is a public method.
- **No mutable module state** beyond the registries that fill at import (`core/policy_registry.py`); no `global` statement (ruff `PLW0603`): state lives in objects that are passed in, so a test sets it up instead of resetting a module.

### A config key, a registry or an if-chain

- **A value someone tunes between runs is a config key**, its default in its one config class (One source of truth), so trying a new value is an edit to a `.toml`, not to the code.
- **Interchangeable implementations chosen by name are a registry**: one per kind of plugin, a subclass of `Registry` (`core/registry.py`, the common code) with its own decorator and lookups, and one instance: `GAMES` (`core/game_registry.py`), `POLICIES` (`core/policy_registry.py`), `ORACLES` (`core/oracle_registry.py`), `NETWORKS` (`agents/networks/network_registry.py`), `SHAPERS` (`env/rl/shaping/shaper_registry.py`), `PROBES` (`telemetry/probe_registry.py`); the ones by side and name share `core/side_registry.py`. A class registers itself with its registry's decorator, so its name lives on it (`@GAMES.register`, `@POLICIES.register(side, name)`, `@ORACLES.register(side, name)`, `@NETWORKS.register(name)`, `@SHAPERS.register(side, name)`, `@PROBES.register(name)`), and callers ask the registry (`GAMES.load(name)`, `POLICIES.make(side, name)`, `NETWORKS.family(kind)`). Each registry has its entry-point group, where a package names the module that registers its items of that kind, and imports those modules at its first lookup, once. Adding one is adding a file, and the code that uses them never lists them.
- **Behaviour that differs by kind belongs to the kind**: a method on each class, or a table keyed by the enum, not an `if` or `match` on the type repeated in every caller (Fowler's Replace Conditional with Polymorphism).
- **An if-chain is for a closed, local decision**: a few cases decided in one place that change only with the rules (`GameFSM.nextState`). A second chain over the same cases elsewhere is the sign it is a kind or a registry.

### Sources

- PEP 8, Style Guide for Python Code: https://peps.python.org/pep-0008/
- PEP 20, The Zen of Python: https://peps.python.org/pep-0020/
- Google Python Style Guide (2.4 exceptions, 2.5 global state, 2.7 comprehensions, 2.10 lambdas, 3.16 naming, 3.18 function length): https://google.github.io/styleguide/pyguide.html
- T. J. McCabe, "A Complexity Measure", IEEE Transactions on Software Engineering, 1976; A. H. Watson and T. J. McCabe, Structured Testing, NIST SP 500-235, 1996 (the limit of 10): https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nistspecialpublication500-235.pdf
- Radon, what it counts and its ranks: https://radon.readthedocs.io/en/latest/intro.html, https://radon.readthedocs.io/en/latest/commandline.html
- Xenon: https://github.com/rubik/xenon
- Ruff's rules (`C901`, `PLR0904` to `PLR1702`, `FBT`, `FIX`, `ERA`, `BLE`, `SLF001`): https://docs.astral.sh/ruff/rules/
- A. van Deursen, "Think Twice Before Using the Maintainability Index", 2014: https://avandeursen.com/2014/08/29/think-twice-before-using-the-maintainability-index/
- Linux kernel coding style (3 levels of indentation, 5 to 10 local variables): https://www.kernel.org/doc/html/latest/process/coding-style.html
- M. Fowler, Refactoring, 2nd ed. (Extract Function, Remove Flag Argument, Replace Conditional with Polymorphism): https://refactoring.com/catalog/
- Google Testing Blog, "Test Behavior, Not Implementation", 2013: https://testing.googleblog.com/2013/08/testing-on-toilet-test-behavior-not.html

## Types and data

- **Value types are frozen dataclasses** (locations, actors, events, configs). Commands are plain dataclasses, because a mirrored board fills in a search's or arrest's result after building it.
- **Enums, not string literals**, for a closed set of values. They are `str` enums when the value is saved, and a saved value never changes.
- **Annotate every value that can be None** as `X | None`, and handle the None.
- **No pydantic**; plain dataclasses with explicit validation where input enters the program.

## One source of truth

- **Each game fact lives in one place.** The board and everything derived from it is `env/components/graph/board.py` (one cached `Board`). The officers are next to `ActorType`, the move track is `env/components/track/move_track.py`, and the nights are `env/components/track/nights.py`. A new rule that the engine and the belief tracker both need goes on `Board`, not into either of them.
- **Each default lives in one place.** A kind of network's shape defaults are on its shape class (`GraphShape`, `FlatShape`), a run's settings in `TrainConfig`, and the evaluation rhythm is defined once. The Makefile passes a knob only when it is set; it never repeats a default.
- **A setting is declared once, on its config's field.** A tunable field is made with `option(default, help)` (`core/option.py`), and a command adds those fields as its options and reads them back (`addOptions`, `optionsOf` in `core/config_options.py`); a per-side table is the same config added under the side's prefix. Commands write by hand only the options a game decides (its sides, episodes, metrics).
- **Paths are defined once**: `agents/paths.py` (the root, the working directory the commands run from), `train/paths.py` (the run outputs under `training/`, and the games' study settings, `research/`).

## The engine

- **A state answers with a `Transition`** (`env/fsm/transition.py`) or None. Transitions go one way and are documented in `env/fsm/fsm.py`; `GameFSM.nextState` alone knows the order of the phases.
- **An illegal command raises `IllegalCommandError`** with the legal commands and the reason. It is never logged and ignored. "Nothing to do" is an empty list.
- **Events are for observers** (trackers, logs, the UI), never for driving the state machine.
- **Facades answer what callers need.** Callers never reach through a facade into a tracker or a private field (`gf.gJack.gJack`). If a caller needs a fact, the facade gets a method for it.

## Errors, logging and resources

- **Library code raises exceptions** (`ValueError` for bad input, found at load time where possible). It does not use `assert` for checks or call `SystemExit`; command-line `main()`s turn exceptions into exit messages.
- **A handler catches what it can handle**: a named exception, never `except Exception` or a bare `except` (ruff `BLE`), so an error nobody expected surfaces where it happened ("Errors should never pass silently", PEP 20).
- **Module loggers** (`logging.getLogger(__name__)`), with per-move detail at DEBUG. `print` is for command-line output only.
- **Resources close themselves**: context managers, and an `ExitStack` when a function opens several.

## Dependencies and tests

- **One set of dependency ranges.** Every package declares the same Python and dependency ranges, with no upper bound unless something is known to break; the one `uv.lock` fixes the versions every package and machine uses.
- **Inject collaborators through protocols** (`Game`, `Trainer`, `MatchPlayer`, `PolicyMaker`, `ScalarWriter`) so that tests pass fakes instead of patching the code under test. Monkeypatching is kept for process-level seams: redirecting `paths` to a temporary folder, or replacing a CLI's entry point.
- **Tests pin behaviour, not implementation.** A test drives the code through what its callers use (public methods, commands, events, saved files) and checks what they see, never a private field or the order of internal calls, so a refactor that keeps the behaviour keeps every test passing. One behaviour per test, its name a sentence saying it (`test_a_wrong_name_says_so`).
- **Every bug fix comes with a test** that fails without it. Every game rule has a test; the rulebook (`packages/env/doc/Letters_From_whitechapel_rulebook.pdf`) is the reference, cited by page.
- **Tests run from the root** (`make test`), with pytest's importlib import mode, so test files of the same name in different packages don't clash. Test directories have no `__init__.py`; only a folder of helpers that re-exports them has one (`packages/train/tests/league/fakes/`). A test imports the helpers of its own package's tests as `packages.<name>.tests.<module>` (the root is on pytest's path), and helpers that several packages' tests use from an installed package, never from another package's `tests/`: `thoth.core.testing` (`steps()`, `present()`), `whitechapel.env.testing` (`activeActor()`, `actingActor()`, the golden replay, `playWholeGame()`), `whitechapel.play.testing` (`advance()`), `thoth.train.testing` (the league CLI's stand-ins).
- **Engine tests are deterministic**: `random` is seeded, and loops are bounded (`thoth.core.testing.bounded`). The engine's fixtures live in `packages/env/tests/engine_parts.py` and `packages/env/tests/conftest.py`. Statistical tests that play many games carry the `slow` marker.
- **The golden games (`packages/env/tests/golden/games.json`) are never re-recorded.** They pin whole games. If a change alters them, the change is wrong, or it changes the rules and needs an explicit decision; that decision also raises the game's `version` (`Game.version`, `WhitechapelGame.version`), since a trace recorded before it no longer replays (`telemetry/replay.py` refuses it). Any game's `version` goes up with every change after which the same seed and moves make another game.
- **Tests narrow Optionals** with `present()` (`thoth.core.testing.present`) and `activeActor()` (`whitechapel.env.testing.actors`). A deliberately wrong type, as in a test of bad input, goes through `typing.cast(Any, ...)` with a comment.

## Lint configuration

- **No filters.** No per-file ignores, no rules downgraded to warnings, no inline `# noqa`, `# type: ignore` or `# pyright: ignore`. When a rule fires, change the code, not the configuration.
- The configuration stays global, in the root `pyproject.toml`. That means ruff's rule selection, the naming ignores that allow camelCase, `UP042` (`class X(str, Enum)` stays), bugbear's list of immutable classes (the frozen dataclasses used as defaults), and the size limits (`[tool.ruff.lint.pylint]`). The preview rules among the limits are named one by one (`explicit-preview-rules`), so no other preview rule comes with them. Pyright runs in basic mode at its own severities. Xenon reads no configuration file: its one setting, the highest rank a function may have, is on its line in the Makefile's `lint`.

## Saved data

- **Runs in progress keep loading.** A format change to checkpoints or league registries must still open the files of a run that is going on, so it can resume on the new code. Once no run uses an old form, the code for it goes: there are no compatibility layers for finished runs.
- **Checkpoints are read and written only through `agents/checkpoint.py`.**
- **Databases go through the SQLAlchemy ORM**, one model per file. Raw SQL strings are not used.
- **The web client's socket events are a contract**: their names and payload shapes change only together with the client.

## Documentation

- **Docs describe the current design**, not its history: no changelogs, ticked task lists or "was/now" notes. Git history records the changes.
- `doc/learning-design.md` is the framework's learning design and `doc/roadmap.md` its next steps; a game's own (its problem, its bots, where its training stands) is in its package's `doc/` (Whitechapel's: `packages/env/doc/learning.md`, which starts at "Where it stands").
- **Comments and docstrings say why, in their own words.** Code never cites a design doc or its sections: the docs point at the code, not the other way round. The one source code cites is the rulebook, by page, when it encodes a rule.
