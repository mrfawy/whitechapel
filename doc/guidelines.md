# Code guidelines

How code in this repository is written. Every change follows them, so the code stays as organised as it is now. The rules apply to the Python packages under `packages/` and the integration tests in `tests/`; the React client (`packages/web`) has its own conventions.

## Before pushing

- `make lint` gives 0 errors and 0 warnings (ruff lint and format, pyright).
- `make test` passes (`make test-fast` while working; CI runs both lint and tests on every pull request).
- `make test-env` passes when a change touches `core` or `env`: they install alone in other projects, without torch, with the newest dependencies they allow (CI runs it on Python 3.11 to 3.13).
- Work happens on a feature branch, merged into `dev` through a pull request.

## Layout

- **A uv workspace of small packages, one job each**, under `packages/<name>/`: its `pyproject.toml`, its code in `src/whitechapel/<name>/`, its tests in `tests/`, and the settings of its commands in `config/<command>.toml` (only its own: nothing collects every package's settings in one place). They share one namespace, `whitechapel` (no `src/whitechapel/__init__.py`), one lock and one configuration (the root `pyproject.toml`).

  | Package | Its job |
  |---|---|
  | `core` | the protocols the game, the networks and the trainer share (`Game`, `Side`, `Policy`, ...) and helpers with no game in them |
  | `env` | the game: the engine (`components/`, `events/`, `commands/`, `fsm/`, `game.py`), its board data (`board/`) and its PettingZoo environment (`rl/`) |
  | `agents` | the networks, their checkpoints, a checkpoint as a policy |
  | `play` | play sessions: a game with a seat per side, the one engine every client drives |
  | `ui` | the pygame board, with the images it draws (`images/`) |
  | `api` | the game server for the web client (Flask-SocketIO, `app.py`) |
  | `train` | the trainer: runs, warm-ups, imitation, the league, network selection, and the tasks around them (`tasks/`) |
  | `toy` | a toy game that implements `Game` in full, for the trainer's and the networks' tests; a development member nothing depends on |

- **A docstring cites a file by its package and its path inside it**: `env/rl/encoding.py` is `packages/env/src/whitechapel/env/rl/encoding.py`. Run outputs are cited from the root (`training/leagues/<name>/`).
- **One class per file**, the file named after the class in snake_case (`IllegalCommandError` lives in `env/fsm/illegal_command_error.py`). Dataclasses, enums, protocols and config classes count as classes. The exception: the engine's catalog files (`env/events/*_events.py`, `env/commands/*_commands.py`) group their many small events and commands.
- **Within a package, modules with one job each.** When a file grows a second responsibility, split it; when a package grows a second job, it becomes another package.
- **A package imports only what its `pyproject.toml` lists**, and the dependencies go one way:
  - `core` depends on no other package.
  - **The engine stands alone:** `env` depends on `core` only, so the game and its environment run without torch, a client or the trainer.
  - `agents` depends on `core` only; `play` on `env` and `core`, and takes its policies ready made.
  - `ui` and `api` present: `ui` depends on `play`, `env`, `agents` and `core`; `api` on `play` and `env`. Presentation (JSON for the web client, colours, labels) lives in the package that presents; what every client shows alike (the officers' colours, the labels) is in `play`.
- **The trainer and the networks know no game.** `train` depends on `agents` and `core`, and like `agents` reaches a game only through the protocols in `core` (`Game`, `Side`, `Policy`, `RewardSettings`, and `GraphSpec` for graph networks: Whitechapel's graph is `env/rl/graph.py`). A game registers itself by name in the `whitechapel.games` entry-point group of its `pyproject.toml` (`whitechapel`, `toy`), and every training command names its game (`--game`, the `game` key of its config; `<module>:<class>` works too). A Whitechapel fact the trainer needs (a metric, how its warm-up records) is a `Game` method, not a literal in `train`. Scripted policies register themselves by side and name (`core/policy_registry.py`), and which ones a league copies, plays or measures against is in its config (each side's teacher, pool and benchmark), never in `train`.
- **Tests mirror the source layout** (`env/components/graph/board.py` is tested in `packages/env/tests/components/graph/`).
- **The trainer's and the networks' tests play the toy game** (`whitechapel.toy`), never Whitechapel, and Whitechapel's tests use neither `train` nor `agents`; the few tests that check them together are in `tests/integration/` at the root.
- **No programs embedded in strings** (no Python source passed to `python -c`, no SQL text). A script is its own file (tests run theirs from `packages/train/tests/scripts/`).

## Naming

- camelCase for functions, methods, variables and dataclass/config fields; PascalCase for classes; UPPER_CASE for module constants; **snake_case for every file and module name**.
- Names a library dictates stay as they are: the PettingZoo/gymnasium API, the SQLAlchemy columns of existing registries, checkpoint keys.
- Names are words, not abbreviations: no one-letter variables or module aliases outside short loops and comprehensions.

## Types and data

- **Value types are frozen dataclasses** (locations, actors, events, configs). Commands are plain dataclasses, because a mirrored board fills in a search's or arrest's result after building it.
- **Enums, not string literals**, for a closed set of values. They are `str` enums when the value is saved, and a saved value never changes.
- **Annotate every value that can be None** as `X | None`, and handle the None.
- **No pydantic**; plain dataclasses with explicit validation where input enters the program.

## One source of truth

- **Each game fact lives in one place.** The board and everything derived from it is `env/components/graph/board.py` (one cached `Board`). The officers are next to `ActorType`, the move track is `env/components/track/move_track.py`, and the nights are `env/components/track/nights.py`. A new rule that the engine and the belief tracker both need goes on `Board`, not into either of them.
- **Each default lives in one place.** Network shapes are in `NetworkSpec`, a run's settings in `TrainConfig`, and the evaluation rhythm is defined once. The Makefile passes a knob only when it is set; it never repeats a default.
- **Paths are defined once**: `agents/paths.py` (the root, the working directory the commands run from), `train/paths.py` (the run outputs under `training/`).

## The engine

- **A state answers with a `Transition`** (`env/fsm/transition.py`) or None. Transitions go one way and are documented in `env/fsm/fsm.py`; `GameFSM.nextState` alone knows the order of the phases.
- **An illegal command raises `IllegalCommandError`** with the legal commands and the reason. It is never logged and ignored. "Nothing to do" is an empty list.
- **Events are for observers** (trackers, logs, the UI), never for driving the state machine.
- **Facades answer what callers need.** Callers never reach through a facade into a tracker or a private field (`gf.gJack.gJack`). If a caller needs a fact, the facade gets a method for it.

## Errors, logging and resources

- **Library code raises exceptions** (`ValueError` for bad input, found at load time where possible). It does not use `assert` for checks or call `SystemExit`; command-line `main()`s turn exceptions into exit messages.
- **Module loggers** (`logging.getLogger(__name__)`), with per-move detail at DEBUG. `print` is for command-line output only.
- **Resources close themselves**: context managers, and an `ExitStack` when a function opens several.

## Dependencies and tests

- **One set of dependency ranges.** Every package declares the same Python and dependency ranges, with no upper bound unless something is known to break; the one `uv.lock` fixes the versions every package and machine uses.
- **Inject collaborators through protocols** (`Game`, `Trainer`, `MatchPlayer`, `PolicyMaker`, `EnvTallies`, `ScalarWriter`) so that tests pass fakes instead of patching the code under test. Monkeypatching is kept for process-level seams: redirecting `paths` to a temporary folder, or replacing a CLI's entry point.
- **Every bug fix comes with a test** that fails without it. Every game rule has a test; the rulebook (`doc/Letters_From_whitechapel_rulebook.pdf`) is the reference, cited by page.
- **Tests run from the root** (`make test`), with pytest's importlib import mode, so test files of the same name in different packages don't clash. Test directories have no `__init__.py`; only a folder of helpers that re-exports them has one (`packages/train/tests/league/fakes/`). A test imports the helpers of its own package's tests as `packages.<name>.tests.<module>` (the root is on pytest's path), and helpers that several packages' tests use from an installed package, never from another package's `tests/`: `whitechapel.core.testing` (`steps()`, `present()`), `whitechapel.env.testing` (`activeActor()`, `actingActor()`, the golden replay), `whitechapel.train.testing` (the league CLI's stand-ins).
- **Engine tests are deterministic**: `random` is seeded, and loops are bounded (`whitechapel.core.testing.bounded`). The engine's fixtures live in `packages/env/tests/engine.py` and `packages/env/tests/conftest.py`. Statistical tests that play many games carry the `slow` marker.
- **The golden games (`packages/env/tests/golden/games.json`) are never re-recorded.** They pin whole games. If a change alters them, the change is wrong, or it changes the rules and needs an explicit decision.
- **Tests narrow Optionals** with `present()` (`whitechapel.core.testing.present`) and `activeActor()` (`whitechapel.env.testing.actors`). A deliberately wrong type, as in a test of bad input, goes through `typing.cast(Any, ...)` with a comment.

## Lint configuration

- **No filters.** No per-file ignores, no rules downgraded to warnings, no inline `# noqa`, `# type: ignore` or `# pyright: ignore`. When a rule fires, change the code, not the configuration.
- The configuration stays global, in the root `pyproject.toml`. That means ruff's rule selection, the naming ignores that allow camelCase, `UP042` (`class X(str, Enum)` stays), and bugbear's list of immutable classes (the frozen dataclasses used as defaults). Pyright runs in basic mode at its own severities.

## Saved data

- **Runs in progress keep loading.** A format change to checkpoints or league registries must still open the files of a run that is going on, so it can resume on the new code. Once no run uses an old form, the code for it goes: there are no compatibility layers for finished runs.
- **Checkpoints are read and written only through `agents/checkpoint.py`.**
- **Databases go through the SQLAlchemy ORM**, one model per file. Raw SQL strings are not used.
- **The web client's socket events are a contract**: their names and payload shapes change only together with the client.

## Documentation

- **Docs describe the current design**, not its history: no changelogs, ticked task lists or "was/now" notes. Git history records the changes.
- `doc/rl-review.md` is the learning design; it starts at "Where we are".
- **Comments and docstrings say why**, and cite the rulebook page when they encode a rule.
