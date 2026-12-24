# whitechapel-probes

The `probe` command and the probes that know no game ([telemetry](../../doc/telemetry.md), "Probes"): a probe reads a trace, replays the positions it needs and asks the game or a player there, and never plays new games. Run by hand, apart from training. The framework (`Probe`, `PROBES`, `ProbeResult`, `ProbeContext`) is telemetry's, without torch; a game's own probes are in its package (Whitechapel's in `env/rl/probes/`).

- `trace_context.py` (`TraceContext`): the command's context, players made by `agents.makePolicy`; `learner.py` (`Learner`): the side a trace measures.
- The probes: `kinds`, `moved`, `agreement`, `rewards`, `critic`, registered by `first_probes.py` (the `whitechapel.probes` entry point).
- `probe_command.py`: `uv run probe` lists every registered probe; `uv run probe <name> <folder or trace> [--<setting> ...]` or `--config <file> <path>` runs them, each result saved beside its trace (`make probe PROBE=<name> TRACE=<path>`).

How it fits with the other packages: [architecture](../../doc/architecture.md).
