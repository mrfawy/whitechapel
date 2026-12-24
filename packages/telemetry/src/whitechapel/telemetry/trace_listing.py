"""What traces hold, as the `traces` command prints it (telemetry/traces.py):
a folder's traces a line each, a trace's games a line each, a game's
decisions a line each. Plain text in aligned columns, read from the trace
files alone: it knows no game, so its sides are the names the trace gives."""

import shlex
from collections import Counter
from collections.abc import Iterable, Sequence
from itertools import chain
from pathlib import Path

from whitechapel.telemetry.game_filter import GameFilter
from whitechapel.telemetry.game_row import GameRow
from whitechapel.telemetry.player_spec import shortSpec
from whitechapel.telemetry.text_table import GAP, aligned, count
from whitechapel.telemetry.trace import Trace
from whitechapel.telemetry.trace_files import FORMAT_VERSION, readSummary, traceBases

FOLDER_COLUMNS = ["trace", "game", "version", "games", "decisions", "wins"]
GAME_COLUMNS = ["seed", "episode"]  # after the game's number, before each side's player
DECISION_COLUMNS = ["step", "side", "action"]
PLAYERS = "players"  # the header's label of the players' lines
# how to watch a game on the board: the Makefile's target, and the command it runs
REPLAY_TARGET = "make replay TRACE={trace} GAME={game}"
REPLAY_COMMAND = "uv run python -m whitechapel.ui.client --replay {trace} --game {game}"


def folderListing(folder: Path) -> list[str]:
    """A line per trace below `folder`: its path from there, its game and the
    game's version, its games and decisions, and each side's wins."""
    bases = traceBases(folder)
    if not bases:
        return [f"no traces below {folder}"]
    rows = [_folderRow(folder, base) for base in bases]
    return [*aligned([FOLDER_COLUMNS, *rows]), "", f"{count(len(bases))} {_traces(len(bases))}"]


def traceListing(trace: Trace, games: GameFilter) -> list[str]:
    """The trace's header, then a line per game that `games` keeps, and how many it kept."""
    kept = [game for game in trace.games if games.keeps(game)]
    sides = sidesOf(trace.games)
    lengths = Counter(decision.game for decision in trace.decisions)
    rows = [_gameRow(game, sides, lengths[game.game]) for game in kept]
    table = aligned([["game", *GAME_COLUMNS, *sides, "winner", "decisions"], *rows])
    matched = f"{count(len(kept))} of {count(len(trace.games))} games" if games.filters else ""
    return [*_header(trace), "", *table, "", matched or f"{count(len(trace.games))} games"]


def gameListing(trace: Trace, base: Path, number: int) -> list[str]:
    """Game `number`'s row and its decisions, then how to watch it on the board."""
    game = trace.gameNumbered(number)
    decisions = trace.decisionsOf(game)
    facts = [
        ["trace", trace.name],
        ["game", f"{game.game} of {count(len(trace.games))} (numbered from 0)"],
        ["seed", str(game.seed)],
        ["episode", game.episode],
        *([side, spec] for side, spec in game.players.items()),
        ["winner", game.winner],
        ["decisions", count(len(decisions))],
    ]
    steps = aligned([DECISION_COLUMNS, *([str(d.step), d.side, str(d.action)] for d in decisions)])
    return [*aligned(facts), "", *steps, "", *_watch(base, number)]


def sidesOf(games: Iterable[GameRow]) -> list[str]:
    """The sides the games name (their players', their winners), in the order they first come."""
    names = chain.from_iterable((*game.players, game.winner) for game in games)
    return list(dict.fromkeys(names))


def wins(games: Sequence[GameRow]) -> str:
    """Each side's wins, as "jack 120, police 180"."""
    winners = Counter(game.winner for game in games)
    return ", ".join(f"{side} {count(winners[side])}" for side in sidesOf(games)) or "-"


def _folderRow(folder: Path, base: Path) -> list[str]:
    summary = readSummary(base)
    games = summary.games
    version, played = str(summary.gameVersion), count(len(games))
    return [str(base.relative_to(folder)), summary.game, version, played, count(summary.decisions), wins(games)]


def _header(trace: Trace) -> list[str]:
    """The trace's name, its game and versions, its size, and who played it."""
    facts = [
        ("trace", trace.name),
        ("game", f"{trace.game}, version {trace.gameVersion}"),
        ("format", str(FORMAT_VERSION)),
        ("games", count(len(trace.games))),
        ("decisions", count(len(trace.decisions))),
    ]
    width = max(len(label) for label, _ in [*facts, (PLAYERS, "")])
    players = aligned(_players(trace.games))
    labels = [PLAYERS, *[""] * (len(players) - 1)]
    lines = [f"{label:<{width}}{GAP}{value}" for label, value in facts]
    return lines + [f"{label:<{width}}{GAP}{line}".rstrip() for label, line in zip(labels, players, strict=False)]


def _players(games: Sequence[GameRow]) -> list[list[str]]:
    """Each side's players, the one of most games first, with the games each played."""
    rows = []
    for side in sidesOf(games):
        specs = Counter(game.players[side] for game in games if side in game.players)
        rows += [[side, spec, count(played), _games(played)] for spec, played in specs.most_common()]
    return rows


def _games(number: int) -> str:
    return "game" if number == 1 else "games"


def _gameRow(game: GameRow, sides: Sequence[str], decisions: int) -> list[str]:
    players = [shortSpec(game.players.get(side, "")) for side in sides]
    return [str(game.game), str(game.seed), game.episode, *players, game.winner, count(decisions)]


def _watch(base: Path, number: int) -> list[str]:
    """How to watch the game on the board."""
    names = {"trace": shlex.quote(str(base)), "game": number}
    return [f"Watch it on the board: {REPLAY_TARGET.format(**names)}", f"  or: {REPLAY_COMMAND.format(**names)}"]


def _traces(number: int) -> str:
    return "trace" if number == 1 else "traces"
