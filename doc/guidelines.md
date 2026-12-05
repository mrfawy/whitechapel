# Code guidelines

How code in this repository is written. Every change follows them, so the code stays as organised as it is now. The rules apply to `server/` (game engine, learning code, play sessions, pygame client, web server); the React client has its own conventions.

## Before pushing

- `make lint` gives 0 errors and 0 warnings (ruff lint and format, pyright).
- `make test` passes (`make test-fast` while working; CI runs both lint and tests on every pull request).
- Work happens on a feature branch, merged into `dev` through a pull request.

## Layout

- **One class per file**, the file named after the class in snake_case (`IllegalCommandError` lives in `fsm/illegal_command_error.py`). Dataclasses, enums, protocols and config classes count as classes. The exception: the engine's catalog files (`events/*_events.py`, `commands/*_commands.py`) group their many small events and commands.
- **Small packages with one job each.** When a file grows a second responsibility, split it.
- **The engine stands alone.** Nothing under `components/`, `events/`, `commands/`, `fsm/`, `rl/` or `game.py` imports `agents`, `ui`, `play`, `web`, `app` or `training`, so the game and its environment run without torch. `agents/` (networks, checkpoints, trained policies) imports none of `play`, `ui`, `web` or `training`; `play` takes its policies ready made. Presentation (JSON for the web client, colours, labels) lives in the layer that presents; what every client shows alike (the officers' colours, the labels) is in `play`.
- **The trainer and the networks know no game.** `training/` and `agents/` reach a game only through the protocols in `core/` (`Game`, `Side`, `Policy`, `RewardSettings`, and `GraphSpec` for graph networks: Whitechapel's graph is `rl/graph.py`); Whitechapel's implementation is `rl/whitechapel_game.py`, and every training command names its game (`--game`, the `game` key of its config). A Whitechapel fact the trainer needs (a bot's name, the warm-up's teachers, a metric) is a `Game` method, not a literal in `training/`. `core/` imports nothing of the project.
- **Tests mirror the source layout** (`components/graph/board.py` is tested in `tests/components/graph/`).
- **The trainer's and the networks' tests play the toy game** (`tests/toy/`, a small `core.game.Game`), never Whitechapel, and Whitechapel's tests use neither `training` nor `agents`; the few tests that check them together are in `tests/integration/`.
- **No programs embedded in strings** (no Python source passed to `python -c`, no SQL text). A script is its own file (tests run theirs from `tests/training/scripts/`).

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

- **Each game fact lives in one place.** The board and everything derived from it is `components/graph/board.py` (one cached `Board`). The officers are next to `ActorType`, the move track is `components/track/move_track.py`, and the nights are `components/track/nights.py`. A new rule that the engine and the belief tracker both need goes on `Board`, not into either of them.
- **Each default lives in one place.** Network shapes are in `NetworkSpec`, a run's settings in `TrainConfig`, and the evaluation rhythm is defined once. The Makefile passes a knob only when it is set; it never repeats a default.
- **Paths are defined once**: `agents/paths.py`, `training/paths.py`.

## The engine

- **A state answers with a `Transition`** (`fsm/transition.py`) or None. Transitions go one way and are documented in `fsm/fsm.py`; `GameFSM.nextState` alone knows the order of the phases.
- **An illegal command raises `IllegalCommandError`** with the legal commands and the reason. It is never logged and ignored. "Nothing to do" is an empty list.
- **Events are for observers** (trackers, logs, the UI), never for driving the state machine.
- **Facades answer what callers need.** Callers never reach through a facade into a tracker or a private field (`gf.gJack.gJack`). If a caller needs a fact, the facade gets a method for it.

## Errors, logging and resources

- **Library code raises exceptions** (`ValueError` for bad input, found at load time where possible). It does not use `assert` for checks or call `SystemExit`; command-line `main()`s turn exceptions into exit messages.
- **Module loggers** (`logging.getLogger(__name__)`), with per-move detail at DEBUG. `print` is for command-line output only.
- **Resources close themselves**: context managers, and an `ExitStack` when a function opens several.

## Dependencies and tests

- **Inject collaborators through protocols** (`Game`, `Trainer`, `MatchPlayer`, `PolicyMaker`, `EnvTallies`, `ScalarWriter`) so that tests pass fakes instead of patching the code under test. Monkeypatching is kept for process-level seams: redirecting `paths` to a temporary folder, or replacing a CLI's entry point.
- **Every bug fix comes with a test** that fails without it. Every game rule has a test; the rulebook (`doc/Letters_From_whitechapel_rulebook.pdf`) is the reference, cited by page.
- **Engine tests are deterministic**: `random` is seeded, and loops are bounded (`tests/bounded.py`). Shared fixtures live in `tests/engine.py` and `tests/conftest.py`. Statistical tests that play many games carry the `slow` marker.
- **The golden games (`tests/golden/games.json`) are never re-recorded.** They pin whole games. If a change alters them, the change is wrong, or it changes the rules and needs an explicit decision.
- **Tests narrow Optionals** with `tests/present.py` (`present()`, `activeActor()`). A deliberately wrong type, as in a test of bad input, goes through `typing.cast(Any, ...)` with a comment.

## Lint configuration

- **No filters.** No per-file ignores, no rules downgraded to warnings, no inline `# noqa`, `# type: ignore` or `# pyright: ignore`. When a rule fires, change the code, not the configuration.
- The configuration stays global. That means ruff's rule selection, the naming ignores that allow camelCase, `UP042` (`class X(str, Enum)` stays), and bugbear's list of immutable classes (the frozen dataclasses used as defaults). Pyright runs in basic mode at its own severities.

## Saved data

- **Runs in progress keep loading.** A format change to checkpoints or league registries must still open the files of a run that is going on, so it can resume on the new code. Once no run uses an old form, the code for it goes: there are no compatibility layers for finished runs.
- **Checkpoints are read and written only through `agents/checkpoint.py`.**
- **Databases go through the SQLAlchemy ORM**, one model per file. Raw SQL strings are not used.
- **The web client's socket events are a contract**: their names and payload shapes change only together with the client.

## Documentation

- **Docs describe the current design**, not its history: no changelogs, ticked task lists or "was/now" notes. Git history records the changes.
- `doc/rl-review.md` is the learning design; it starts at "Where we are".
- **Comments and docstrings say why**, and cite the rulebook page when they encode a rule.
