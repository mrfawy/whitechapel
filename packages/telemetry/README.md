# thoth-telemetry

What played games leave behind: a trace, a row per game and per decision, only what a replay can't rebuild ([telemetry](../../doc/telemetry.md)). It knows games only through `core`'s protocols, and needs no torch and no trainer.

- `game_row.py` (`GameRow`: seed, episode, players, winner, `draw` for a drawn game), `decision_row.py` (`DecisionRow`: side, move), `trace.py` (`Trace`): the records, in plain values.
- `recorder.py` (`Recorder`): a game's environment wrapped, recording its games as they pass, and changing none of them.
- `trace_files.py` (`writeTrace`, `readTrace`, `readSummary`; `baseOf`, `traceBases`): a trace as two Parquet files, `<base>.games.parquet` and `<base>.decisions.parquet`, with the game's version and the format's in their metadata; `replay.py` (`replay`): a traced game's positions, rebuilt from its seed and its moves; `recorded_policy.py` (`RecordedPolicy`): a side's recorded moves played again as its policy, which the pygame board's replay seats (`make replay TRACE=<trace> GAME_NUMBER=<n>`).
- `traces.py`: the `traces` command, what traces hold, read only and for any game: `uv run traces <folder>` a line per trace below it, `uv run traces <trace>` its players and a line per game (`--winner`, `--player` to filter), `--game <n>` a game's decisions; `make traces TRACE=... [GAME_NUMBER=<n>]` runs it, and with no path it says how. Its text is `trace_listing.py`'s.

- The probe framework, without torch ([Probes](../../doc/telemetry.md#probes)): `probe.py` (`Probe`), `probe_registry.py` (`PROBES`, entry points `thoth.probes`), `probe_result.py` (`ProbeResult`), `probe_context.py` (`ProbeContext`, a protocol: the trace, its game, its replay, players to ask), `trace_positions.py` (`positions`), `probes_section.py` (a config's `[probes]` as ready probes), `result_files.py` (a result beside its trace); `testing/bot_context.py` (`BotContext`, a context of bots, for tests without torch). The probes themselves and the `probe` command are in `probes` and in a game's package.

How it fits with the other packages: [architecture](../../doc/architecture.md).
