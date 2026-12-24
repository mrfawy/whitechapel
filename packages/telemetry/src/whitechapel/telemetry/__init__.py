"""What played games leave behind (doc/telemetry.md): a trace, a row per game
and per decision, only what a replay can't rebuild (a game's seed, players
and winner; each decision's side and move), the same columns for every game;
recorded by wrapping a game's environment, saved as two Parquet files, and
replayed from each game's seed and moves; and the framework probes over
traces are built on (doc/telemetry.md, "Probes"). It knows games only through
core's protocols, and needs no torch and no trainer.

    game_row.py        GameRow: one game of a trace
    decision_row.py    DecisionRow: one decision of a traced game
    trace.py           Trace: a trace's rows, as a recorder fills them
    recorder.py        Recorder: a game's env that records its games as they pass
    open_game.py       OpenGame: the game a recorder is following
    trace_columns.py   a row class's columns in Arrow's types
    trace_files.py     writeTrace, readTrace: a trace's two Parquet files
    trace_summary.py   TraceSummary: a trace without its decisions, for listings
    replay.py          replay: a traced game's positions, played again
    recorded_policy.py RecordedPolicy: a side's recorded moves as its policy (the UI's replay)
    traces.py          the `traces` command: what traces hold (uv run traces <path>)
    trace_listing.py   its text: a folder's traces, a trace's games, a game's decisions
    game_filter.py     GameFilter: the games of a trace it lists
    text_table.py      rows of text in aligned columns
    player_spec.py     a player's spec in short
    evaluation_names.py a run's evaluation's names: its trace (eval-<decisions>) and its network

    probe.py           Probe: a question over a trace, its settings and its result
    probe_registry.py  PROBES: the probes by name (entry points "whitechapel.probes")
    probe_result.py    ProbeResult: the parent of every probe's answer
    probe_context.py   ProbeContext: what a probe may use (a protocol)
    position.py        Position: a traced decision played again to it
    trace_positions.py positions: a traced game's positions, through a context
    probe_settings.py  a probe's settings, read like a command's options
    settings_parser.py SettingsParser: a refused setting as a ValueError
    no_options.py      NoOptions: the settings of a probe that has none
    probes_section.py  probesOf, probesFrom: a config's [probes] section as ready probes
    result_files.py    writeResult, readResult, keptResult: a result beside its trace
    testing/           BotContext: a context of bots, for tests without torch
"""
