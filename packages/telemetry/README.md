# whitechapel-telemetry

What played games leave behind: a trace, a row per game and per decision, only what a replay can't rebuild ([telemetry](../../doc/telemetry.md)). It knows games only through `core`'s protocols, and needs no torch and no trainer.

- `game_row.py` (`GameRow`: seed, episode, players, winner), `decision_row.py` (`DecisionRow`: side, move), `trace.py` (`Trace`): the records, in plain values.
- `recorder.py` (`Recorder`): a game's environment wrapped, recording its games as they pass, and changing none of them.
- `trace_files.py` (`writeTrace`, `readTrace`): a trace as two Parquet files, `<base>.games.parquet` and `<base>.decisions.parquet`, with the game's version and the format's in their metadata; `replay.py` (`replay`): a traced game's positions, rebuilt from its seed and its moves.

How it fits with the other packages: [architecture](../../doc/architecture.md).
