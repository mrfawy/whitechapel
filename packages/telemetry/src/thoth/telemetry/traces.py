"""The `traces` command: what traces hold, read only (doc/telemetry.md,
"Seeing what a trace holds"). It reads the trace files alone: it never writes
and never loads a game, so it lists any game's traces."""

import argparse
from pathlib import Path

from thoth.telemetry.game_filter import GameFilter
from thoth.telemetry.trace_files import readTrace, traceAt
from thoth.telemetry.trace_listing import folderListing, gameListing, traceListing

DESCRIPTION = """\
What traces hold. A trace is played games (doc/telemetry.md), kept minimal:
each game's seed, episode, players and winner, and every decision's side and
action, so that any game can be played again exactly. It is two Parquet
files, <trace>.games.parquet and <trace>.decisions.parquet: a run's
evaluations (training/checkpoints/<run>/traces/eval-<decisions>.*, an
imitate run's teacher's traces/teacher.*), a league's matches
(training/leagues/<name>/traces/matches-<generation>.*) and the games played
or watched on a game's board (training/play/traces/<YYYYMMDD-HHMMSS>.*). The games
of a trace are numbered from 0, in the order they finished within that trace."""

EXAMPLES = """\
examples:
  uv run traces training/checkpoints          a line per trace below a folder
  uv run traces <trace>                       its header and players, a line per game
                                              (<trace>: .../traces/eval-49152, or either of its files)
  uv run traces <trace> --winner police --player heuristic
                                              only the games police won where heuristic played
  uv run traces <trace> --game 12             game 12's row and every decision
  make traces TRACE=<folder or trace> [GAME=<n>] [ARGS="--winner police"]
                                              the same, through make

replay a game: telemetry's replay(game, trace, row) rebuilds every position of it,
and RecordedPolicy plays its recorded moves; a game's own viewer may build on them"""


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="traces", description=DESCRIPTION, epilog=EXAMPLES, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("path", type=Path, nargs="?", help="a folder, or a trace: its base path or either of its files")
    p.add_argument("--game", type=int, default=None, help="a trace's game, by its number: its decisions")
    p.add_argument("--winner", default=None, help="a trace's games that this side won")
    p.add_argument("--player", default=None, help="a trace's games where some side's player spec contains this text")
    return p


def listing(path: Path, game: int | None, games: GameFilter) -> list[str]:
    """What the path holds: a folder's traces, a trace's games, or one game's
    decisions; ValueError for a path that isn't a folder or a trace, or a
    game the trace doesn't have."""
    if path.is_dir():
        if game is not None or games.filters:
            raise ValueError(f"{path} is a folder: --game, --winner and --player are for a trace")
        return folderListing(path)
    base = traceAt(path)
    trace = readTrace(base)
    if game is None:
        return traceListing(trace, games)
    if games.filters:
        raise ValueError("--winner and --player choose among a trace's games: not with --game")
    return gameListing(trace, game)


def main(argv: list[str] | None = None) -> None:
    command = parser()
    args = command.parse_args(argv)
    if args.path is None:
        command.print_help()
        return
    try:
        lines = listing(args.path, args.game, GameFilter(args.winner, args.player))
    except (ValueError, OSError) as e:  # not a trace or a folder, a file unreadable, a game it doesn't have
        raise SystemExit(str(e)) from e
    print("\n".join(lines))
