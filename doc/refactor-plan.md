# Refactor plan: server and pygame client

A behaviour-preserving refactor for readability, organisation and maintainability. It came from a code review of `server/` (engine, learning code, play sessions, pygame client). The PRs below are steps on one branch, merged into `dev` together; items are ticked as they land. Saved checkpoints and league registries stay loadable throughout.

## Decisions (user)

- **Naming:** camelCase for functions, methods, variables and config fields; PascalCase for classes; **snake_case for every file and module name**. Names required by libraries stay (PettingZoo/gymnasium API, SQLAlchemy columns of existing registries, checkpoint keys).
- **Tooling:** ruff (lint and format) and pyright, run by `make lint` and on every PR.
- **Network defaults:** one source of truth, the league's: graph networks 3 layers, 64 wide (the flat network keeps 256).
- **Illegal commands:** the engine raises an `IllegalCommand` error (with the legal options) instead of logging and ignoring.
- **Space key in watch mode:** steps one move only while paused, as the button shows.
- **`make watch`:** retired; `make play MODE=watch` gains its options (greedy, night 1 only, a decision trace).
- **Web API:** the existing socket events stay compatible (the React client keeps working until it is rebuilt); behind them, one session per room with a lock, plus a generic play-command event.
- **Delivery:** all PRs stack on one branch (`refactor/tooling`) and merge into `dev` together; tests stay green at every step, and the game rules gain tests where coverage is thin.

## Bugs found by the review (PR 2, each with a test)

- [x] An officer can be moved out of turn: `HuntingTheMonster` checks only the destination (on officer 1's turn, a move naming officer 5 moves officer 5 and skips 2–4).
- [x] Every event's instance `.id` is the builtin `id` function (`super().__init__(id)` in the event catalogs).
- [ ] The web API can't finish Jack's turn on his hideout (no declare / stay silent), nor make alley or coach moves. (PR 8: the generic play-command event.)
- [x] `getGameSate` crashes with the belief off, or before the first setup (`activeSpots` started as `None`; no active player yet).
- [x] `BoardLocation.__eq__` / `Actor.__eq__` raise when compared with anything else (e.g. `None`).
- [ ] The space key steps a running watch game while the Step button shows disabled. (PR 7: key bindings from the buttons.)
- [x] Network-shape defaults disagree (`make train` 2 layers, warm-up and league 3; flat network 256 vs 64). `NetworkSpec` is the one source: graph networks 3 layers, 64 wide, the flat network 256 (so `make train` now builds 3 layers, as decided).
- [x] League match seeds collide once player ids pass 1000 (~250 generations): flagged in the code; a fix would change which games new pairs play.

- [x] Rule tests where coverage was thin (`tests/fsm/test_game_rules.py`, `tests/test_events.py`, `tests/components/test_equality.py`): the Time of the Crime gives 15–19 moves; officers around Jack block his normal moves; officers move in turn; clues are tonight's trail only; the public record starts each night afresh and keeps the crime scenes; one hideout all game.

## PR 1: tooling and a safety net (no behaviour change)

- [x] ruff and pyright configured in `server/pyproject.toml`; `make lint` (and `make format`); a GitHub Actions workflow running lint and tests on every PR. Pyright's existing errors (448, mostly `None` checks and argument types) are warnings for now, each rule marked with the PR that clears it; every other rule fails.
- [x] ruff's automatic fixes: unused imports, import order, builtin generics and `X | None`, `super()`; `ruff format`; the rest by hand (the `l` variables renamed, `GameOptions` a frozen dataclass).
- [x] Dead code removed (each verified unused): `ui/UIGraph.py`, `UI.mainloop`, `Game.py`'s `__main__`, the unused `GraphLoader`/`GraphTraversal` helpers, `GameConfig`'s unused constants, `CommandMask`/`MoveJackMask`/`PlaceJack`/`PlacePolice`, `JackWon`, `MoveTrackAdvance`, the `SpotActivated` listener, unused `BoardGraph` helpers, `Registry.best`, unneeded lazy imports. (`PoliceTracker.getPossibleMoves` and `GraphFacade.getMaxDist` stay until PR 5 merges the duplicated rules.)
- [x] A smoke test for `train.run()`; a `slow` marker for the statistical tests (`make test-fast` skips them); bounded loops in the tests (`tests/bounded.py`); `random` seeded before every engine test; the pygame tests' headless setup in a `conftest.py`.

## PR 3: file names (snake_case) and package layout

- [x] Every module renamed to snake_case (73 files, `git mv`: `Game.py` → `game.py`, `fsm/EscapeTheNight.py` → `fsm/escape_the_night.py`; the catalogs `events/game_events.py`, `commands/jack_commands.py`; the old renderer `ui/belief_layer.py`, `ui/watch_panel.py`, …), imports and readable module aliases updated (`hell`, `hunting`, `clues`, `escape` instead of `h`, `hm`, `cl`, `es`), `__init__.py` in every package; ruff's module-name rules are on.
- [x] Tests mirror the source layout (`tests/components/graph/`). Shared engine fixtures landed with PR 5: `tests/engine.py` (`Engine.new()`, `placeOfficers`) and `tests/conftest.py` (`engine`, `ee`, `gf`, `tf`, `fsm`, `everyCrossingHeld`).

## PR 4: engine data types and structure

- [x] Locations, actors, commands and events become frozen dataclasses; pydantic v1 is dropped; legality is `cmd in legal`; one `emit(ee, event)` helper. Locations, `Actor`, `LevelConfig` and events are frozen; commands are plain dataclasses (a mirrored board fills in a search's or arrest's result after building it; those results are `compare=False`). `LevelConfig` and `NightSetup` hold tuples. A search or arrest must now name the officer whose turn it is, as a police move already had to. `Game.reset` emits a real `GameReset()`.
- [x] Domain types out of the catalogs (`ActorType`, `MoveKind`, `GameStatus`, `Event`); `Actor` and `PoliceActor` merged: events and commands stop importing each other. `components/track/actor_type.py`, `components/track/move_kind.py`, `fsm/game_status.py`, `fsm/game_status_reason.py`, `events/event.py`; `Noop` moved to the game-command catalog (one class per file).
- [x] The board as one immutable, cached object in `components/graph/` (replacing three hand-rolled global caches); networkx wrappers removed; JSON serialisers moved to the web server. `board_loader.loadBoard()` (`functools.cache`) gives the one `Board`, whose derived facts (street paths, distances, neighbours, alleys, the spots next to each crossing, the longest path) are `cached_property`s; `board_topology.py` holds the adjacency searches. `web/graph_json.py` and `web/shortest_paths.py` serve `app.py` (a spot-to-crossing shortest-path query returns no paths instead of crashing). The facades still expose `gJack`/`gPolice`/`gBoard` until PR 5.
- [x] One place for each game fact: the officers (`OFFICERS` next to `ActorType`), the move-track layout (`components/track/move_track.py`), the nights and their tokens (`components/track/nights.py`, read by the `Level*State` classes until PR 5 collapses them), the unreachable distance and the longest path (`Board`).

## PR 5: the FSM and the facades

- [x] One-way, documented state transitions; `IllegalCommand` raised for illegal commands. A state's `onEntry`/`processCmd` returns a `Transition` (`fsm/transition.py`) or None; events are for the trackers and observers only (`GameFSM` listens to none; the game starts with `GameFSM.start()`). The contract is in `fsm/fsm.py`; switching away from the end state raises. `IllegalCommand` (`fsm/illegal_command.py`) carries the command, the legal commands and why; every state raises it, a command after the game too. The web server answers an illegal move with a toast. "Nothing to do" is `[]` everywhere: `Noop` and `BootstrapHell` are gone. State ids are the class names.
- [x] One table-driven `NightStart` replacing `Level1–4State` (same random draws); one next-phase function instead of the hidden import cycle between the night phases. `GameFSM.nextState` is the one place that knows the order of the phases; the night phases share their night's `LevelConfig` as `NightPhase`s and import none of each other. `HuntingTheMonster` activates the next officer itself instead of listening to its own `PoliceMoved`.
- [x] The rules (not a tracker) announce a used move; the stale listener-order comment fixed. `EscapeTheNight.move` emits `JackMoved`, then `MoveAdvanced`; the real ordering contract is in `TrackingFacade`.
- [x] The facades answer what callers need (no `gf.gJack.gJack`, no reaching into trackers or private fields); one police-move rule; rules shared by the engine and the belief tracker live in one place. `GraphFacade`: `spot(id)`, `crossing(id)`, `getRedSpots`, `getYellowCrossings`, `boardGraph/jackGraph/policeGraph`, `getPossiblePoliceMoves`, `coachFirstLegs/coachSecondLegs`; the idx-based rules are on `Board` (`normalMoves`, `coachFirstLegs`, `coachSecondLegs`), used by the belief tracker directly. `TrackingFacade`: `movesLeft`, `coachLeft`, `alleyLeft`, `coachInProgress`, `lastMoveKind`, `policePositions`; its trackers are private except two read models, `belief` and `publicRecord`. `getGameSate` → `getGameState`. `MovementPlanner`, `PoliceTracker.getPossibleMoves`, `getMaxDist`, `distToAgent` removed; staying put is the loader's self-loop (G1), commented and tested.
- [x] Module loggers, per-move lines at DEBUG, no `print` (engine and web server; the training CLIs print their output). The loader raises on an alley naming an unknown spot. `LevelConfig` holds the `GameOptions`; trackers' `reset()` folded into their constructors; Optional annotations where values can be None. Pyright: `reportOptionalIterable` and `reportRedeclaration` are errors again.
- [x] Tests: an illegal command in every phase; the night chain through `NightStart`; the board loader's graphs; `SpecialMoveTracker`, `PublicRecordTracker`, `NightTracker`, `JackTracker`, `PoliceTracker`; the police-move and coach rules on the path the game uses.

## PR 6: learning code

- [x] `TrainConfig` dataclass instead of building argv and re-parsing it; a structured trainer request (fakes stop decoding run names). `TrainConfig` (frozen, camelCase) holds one run's settings with an explicit `opponentLabel`, the `RewardConfig`, and `network` or `init` (not both); the CLI maps its flags to it (`configOf`), the curriculum and the league build it directly; `NetworkSpec.trainArgs` is gone. `train.run(TrainRequest)`; the curriculum hands its trainer a `StageTrainRequest`, the league a `LeagueTrainRequest` (the `Trainer` protocol), so the fakes read the stage, generation and role. `--net/--hidden/--layers` come from `training/network_arguments.py`.
- [x] `train.py` split: a logged `PPOConfig`, an evaluation tracker, a thin `run()` that closes its resources. `PPOConfig` holds the former literals and goes, with the whole config, to TensorBoard and each checkpoint's meta (`meta["config"]`); `EvaluationTracker` replaces the closures over `envStep`/`lastRate` (`SingleAgentEnv.TALLIES` names the counters once); the PPO wiring is in `training/ppo.py`, the envs and the random baseline in `training/envs.py`; `run()` closes the workers, the probe env and the writer in an `ExitStack`. `--init` raises `ValueError`, which `main()` turns into the exit message.
- [x] One `Checkpoint` reader/writer (file format unchanged). `rl/checkpoint.py` (`load`, `save`, `new`, `networks`, `player`), legacy defaults in `load` only; every checkpoint under `training/` still loads and plays. `rl/checkpoints.py` and `NetworkSpec.saveNew` are gone.
- [x] The league split: pruning as a pure function, TensorBoard records in their own class, the match player and policy factory injected; the registry as a context manager. `pruning.pruned()` (with direct tests), `LeagueCurves`, `League(config, registry, trainer, playMatch, makePolicy)` with `MatchPlayer`/`PolicyMaker` protocols (tests use `ScriptedLeague`, no monkeypatching), `matches.matchSeed()` (formula unchanged), `DeploymentScore`, `MetaGame.isComplete()` in the standings, `LeagueConfig` options carrying their help (`location`/`folder`, `startJack: str | None`), `BestResponse.lastRate` mapped to the `trainRate` column (an older registry opens unchanged), `Registry.matches(after=)` removed, logging through module loggers.
- [x] Action decoders on `Encoding`; paths in `rl/paths.py` and `training/paths.py`; enums for network kind, episode and metric; one source of defaults (the Makefile stops repeating them). `jackMove`/`isJackMove`/`jackMoveKind`/`jackMoveSpot`, `policeMove`/`policeSearch`/`policeArrest`/`policeActionKind`/`policeTarget` (indices unchanged, pinned by a test); `policeObservation` in named helpers (columns byte-identical); `NetworkKind`, `Aggregation`, `Episode`, `Metric`, `PoliceActionKind` (str enums, the saved strings unchanged); the Makefile passes a knob only when set, and `make league CURRICULUM=…` uses the league's new `--curriculum NAME`. `envs` and the curriculum's and league's evaluation rhythm (10,000 decisions, 40 games) are defined once.
- [x] Small items: `RewardConfig.withoutBelief()`, one play-a-game loop, no `assert`/`SystemExit` in library code, `test_league.py` split by section. Also: `RewardConfig` fields and the env's own options camelCase (`singleNight`, `rewardConfig`, `policeBelief`); `rl/whole_game.py` `playWholeGame` (the golden replay keeps its own loop); `random_policy.py`, `policy_mix.py`, `trained_policy.py`; `tianshou>=2.0`; the tests in `tests/rl/league/` (one file per section, helpers and conftest), the PolicyMix tests in `test_policies.py`. Pyright: `rl/` and `training/` have no warnings left; five rules are errors again. Left: the tests' own warnings (mostly `Registry.response()`'s Optional in `tests/rl/league/`), and `training/watch.py` and `showdown.py` still print (they are command-line output; `make watch` retires in PR 7).

## PR 7: play sessions and the pygame client

- [ ] The Session as the UI's only window onto the game: a `phase` property, read-only game facts, the mirrored-search answer, the suggestion cache.
- [ ] One board view; `make watch` and the env's pygame renderer retired into `make play MODE=watch` (with greedy, night 1 only and a decision trace).
- [ ] `Client` split into prompts, a board overlay and a lean controller; key bindings come from the buttons.
- [ ] `ui/utils.py` split into geometry, assets and shapes; scipy dropped from the `ui` group; every colour in `palette.py`; one officer-name helper; `EventLog` moved to `play/` with tests; small enums and dataclasses for setup steps, button tones and panel lines.

## PR 8: the web server, with the web client (R12)

- [ ] One game per room on `play.Session`, with a lock; one generic play-command handler from the legal commands; socket-level gameplay tests; the unused `redis` dependency dropped.
