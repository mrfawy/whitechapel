"""Watch, replay and play Connect Four on PettingZoo's own board: its renderer
(render mode "human") draws every position, in a pygame window.

    python -m connectfour.viewer                                # watch greedy (red) against random (yellow)
    python -m connectfour.viewer --red <spec> --yellow <spec>   # watch two players: bots by name or checkpoints (.pt)
    python -m connectfour.viewer --replay <trace> --game <n>    # a traced game again (uv run traces <trace> lists them)
    python -m connectfour.viewer --play red --yellow <spec>     # you play red, the player answers as yellow

(make connect-four ARGS="..." runs the same.) A checkpoint needs the networks
extra (thoth-agents, torch); bots need nothing more.

Keys: space pauses or goes on; the right arrow plays one move on, the left
arrow takes one back, and either pauses (a move played already is played
again, never chosen anew); 1 to 7, or a click on a column, drops your piece
(play: on your turn, after the moves on the board); n starts a new game; q or
Escape quits. The window's title says whose turn it is, or how the game ended.
"""

import argparse
import random
from collections.abc import Mapping, Sequence
from pathlib import Path

import pygame
from pettingzoo.classic.connect_four.connect_four import raw_env

from connectfour.connect_four_env import ConnectFourEnv
from connectfour.connect_four_game import GAME_EPISODE, ConnectFourGame
from connectfour.connect_four_side import ConnectFourSide
from thoth.core.observation_keys import EPISODE_END
from thoth.core.policy import Policy
from thoth.core.policy_registry import POLICIES
from thoth.telemetry.replay import replay
from thoth.telemetry.trace_files import readTrace, traceAt

GAME = ConnectFourGame()
COLUMNS = 7
GRID_SHARE = 91 / 99  # PettingZoo's board image: the columns' share of its width, centred
FRAMES = 30  # the window's checks a second, between the board's own frames
KEY_COLUMNS = {getattr(pygame, f"K_{column + 1}"): column for column in range(COLUMNS)}


class Viewer:
    """A game on the board and what plays it: its moves so far, and how many
    of them the board shows (`shown`). A seat's player is a policy, or None
    for the person at the window; a replay's game has its moves from the start
    and no players. Every position is the game's env stepped from its seed with
    the moves up to it, so going back and on shows the same game."""

    def __init__(self, players: Mapping[ConnectFourSide, Policy | None], moves: Sequence[int] = (), seed: int = 0):
        self.players = dict(players)
        self.env: ConnectFourEnv = GAME.env(GAME_EPISODE, frozenset())
        self.seed, self.moves, self.shown, self.rng = seed, list(moves), 0, random.Random(seed)
        self.newGame(seed, moves=moves)

    @property
    def over(self) -> bool:
        return all(self.env.terminations.values())

    @property
    def toMove(self) -> ConnectFourSide:
        return self.env.sideToMove()

    def newGame(self, seed: int, moves: Sequence[int] = ()) -> None:
        """A new game from `seed`: the players start their episode, the board is empty."""
        self.seed, self.moves, self.shown = seed, list(moves), 0
        self.env.reset(seed=seed)
        self.rng = random.Random(seed)
        for player in self.players.values():
            if player is not None:
                player.startEpisode(self.rng)

    def forward(self) -> bool:
        """One move on: the next of the moves played already, or else a new one
        when a player (not the person) is to move; whether the board changed."""
        if self.over:
            return False
        if self.shown < len(self.moves):
            self.env.step(self.moves[self.shown])
            self.shown += 1
            return True
        player = self.players.get(self.toMove)
        if player is None:
            return False
        return self._play(player.act(self.env, self.rng))

    def back(self) -> bool:
        """One move back (the moves after it kept, to play again); whether the board changed."""
        if self.shown == 0:
            return False
        self.env.reset(seed=self.seed)
        for move in self.moves[: self.shown - 1]:
            self.env.step(move)
        self.shown -= 1
        return True

    def drop(self, column: int) -> bool:
        """The person's piece in `column`: on their turn, when the column isn't
        full; the moves after the board's are dropped. Whether it was played."""
        if self.over or not self.personPlays(self.toMove) or column not in self.env.legalActions():
            return False
        del self.moves[self.shown :]
        return self._play(column)

    def personPlays(self, seat: ConnectFourSide) -> bool:
        """Whether the person at the window plays `seat`."""
        return seat in self.players and self.players[seat] is None

    def status(self) -> str:
        """Whose turn it is, or how the game ended."""
        if not self.over:
            return f"{self.toMove.value} to move (move {self.shown + 1})"
        end = self.env.infos[self.toMove][EPISODE_END]
        return "a draw" if end.winner is None else f"{end.winner.value} won"

    def _play(self, column: int) -> bool:
        self.env.step(column)
        self.moves.append(column)
        self.shown += 1
        return True


def columnAt(x: float, width: float) -> int:
    """The column under a click at `x` on PettingZoo's board `width` wide."""
    margin = width * (1 - GRID_SHARE) / 2
    return min(COLUMNS - 1, max(0, int((x - margin) * COLUMNS / (width * GRID_SHARE))))


def playerOf(seat: ConnectFourSide, spec: str) -> Policy:
    """A bot by its registered name, or else a checkpoint (the networks extra)."""
    if spec in POLICIES.names(seat):
        return POLICIES.make(seat, spec)
    from thoth.agents import makePolicy  # torch, only for a checkpoint: bots play without it

    return makePolicy(GAME, seat, spec)


def viewerOf(args: argparse.Namespace) -> Viewer:
    """The viewer the options ask for: a traced game, a person against a player, or two players."""
    if args.replay is not None:
        trace = readTrace(traceAt(Path(args.replay)))
        row = trace.gameNumbered(args.game)
        list(replay(GAME, trace, row))  # the trace's game plays the same here (ValueError otherwise)
        return Viewer({}, [decision.action for decision in trace.decisionsOf(row)], row.seed)
    specs = {ConnectFourSide.red: args.red, ConnectFourSide.yellow: args.yellow}
    players: dict[ConnectFourSide, Policy | None] = {seat: playerOf(seat, spec) for seat, spec in specs.items()}
    if args.play is not None:
        players[ConnectFourSide(args.play)] = None
    return Viewer(players, seed=args.seed)


def show(viewer: Viewer, *, paused: bool) -> None:
    """The window until it is closed: the board drawn by PettingZoo's renderer
    whenever it changes, moves played on while not paused."""
    board = raw_env(render_mode="human")
    board.reset()
    draw(board, viewer)
    clock = pygame.time.Clock()
    while True:
        for event in pygame.event.get():
            answer = handled(viewer, event, board.screen.get_width() if board.screen else 1, paused=paused)
            if answer is None:
                board.close()
                return
            changed, paused = answer
            if changed:
                draw(board, viewer)
        if not paused and viewer.forward():
            draw(board, viewer)
        clock.tick(FRAMES)


def handled(viewer: Viewer, event: pygame.event.Event, width: int, *, paused: bool) -> tuple[bool, bool] | None:
    """What an event does: whether the board changed, and whether play is
    paused now; None to quit."""
    if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key in (pygame.K_q, pygame.K_ESCAPE)):
        return None
    if event.type == pygame.MOUSEBUTTONDOWN:
        return viewer.drop(columnAt(event.pos[0], width)), False
    if event.type != pygame.KEYDOWN:
        return False, paused
    return keyed(viewer, event.key, paused=paused)


def keyed(viewer: Viewer, key: int, *, paused: bool) -> tuple[bool, bool]:
    """What a key does (but quitting): whether the board changed, and whether play is paused now."""
    if key in KEY_COLUMNS:
        return viewer.drop(KEY_COLUMNS[key]), False
    if key == pygame.K_SPACE:
        return False, not paused
    if key == pygame.K_RIGHT:
        return viewer.forward(), True
    if key == pygame.K_LEFT:
        return viewer.back(), True
    if key == pygame.K_n:
        viewer.newGame(viewer.seed + 1)
        return True, paused
    return False, paused


def draw(board: raw_env, viewer: Viewer) -> None:
    """The position on PettingZoo's board: its cells, drawn by its own renderer, the status as the title."""
    board.board = viewer.env.cells()
    board.render()
    pygame.display.set_caption(f"Connect Four: {viewer.status()}")


def parseArgs(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    seats = [seat.value for seat in ConnectFourSide]
    p.add_argument("--red", default="greedy", help="red's player: a bot (greedy, random) or a checkpoint .pt")
    p.add_argument("--yellow", default="random", help="yellow's player: a bot (greedy, random) or a checkpoint .pt")
    p.add_argument("--play", choices=seats, default=None, help="the seat you play yourself (keys 1-7 or a click)")
    p.add_argument("--replay", default=None, help="a trace (its base path or either file) to watch a game of again")
    p.add_argument("--game", type=int, default=0, help="--replay: the game's number in the trace")
    p.add_argument("--seed", type=int, default=0, help="the game's seed: the players' random choices")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parseArgs(argv)
    try:
        viewer = viewerOf(args)
    except ValueError as e:
        raise SystemExit(str(e)) from e
    show(viewer, paused=args.replay is not None)


if __name__ == "__main__":
    main()
