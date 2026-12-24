"""What played games leave behind (doc/telemetry.md): a trace, a row per game
and per decision, only what a replay can't rebuild (a game's seed, players
and winner; each decision's side and move), the same columns for every game;
recorded by wrapping a game's environment, saved as two Parquet files, and
replayed from each game's seed and moves. It knows games only through core's protocols,
and needs no torch and no trainer.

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
"""
