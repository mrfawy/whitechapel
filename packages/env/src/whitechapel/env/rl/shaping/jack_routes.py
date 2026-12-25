import heapq

import numpy as np

from whitechapel.env.components.graph.board import Board

NO_WAY = 99  # track spaces: more than any night has


class JackRoutes:
    """Jack's ways home with the officers frozen where they stand (rulebook pp.
    15, 19-20): a normal move is one track space and can't pass a police-held
    crossing; an alley is one space and a coach two (both legs), each ignoring
    the police and spending a token; only a normal move onto the hideout gets
    him home (rulebook pp. 16, 18). For the police's formation terms (terms.py: `blocked`,
    `arrestCoverage`)."""

    def __init__(self, board: Board):
        self.board = board

    def fewestMovesHome(self, start: int, home: int, held: frozenset[str], tokens, avoid=frozenset()) -> int:
        """The fewest track spaces from `start` to `home` (NO_WAY if he can't get
        there at all), never onto a spot in `avoid`."""
        best = {(start, tokens.coach, tokens.alley): 0}
        queue = [(0, start, tokens.coach, tokens.alley)]
        while queue:
            cost, spot, coach, alley = heapq.heappop(queue)
            if cost > best[(spot, coach, alley)]:
                continue
            if home in self.board.normalMoves(spot, held) and home not in avoid:
                return cost + 1
            for to, c, a, spaces in self._moves(spot, held, coach, alley):
                if to not in avoid:
                    _push(queue, best, (to, c, a), cost + spaces)
        return NO_WAY

    def earliestArrival(self, start: int, held: frozenset[str], tokens) -> np.ndarray:
        """Per spot, the fewest track spaces for Jack to get there (NO_WAY where he can't)."""
        arrival = np.full(len(self.board.spotDistances), NO_WAY, dtype=float)
        best = {(start, tokens.coach, tokens.alley): 0}
        queue = [(0, start, tokens.coach, tokens.alley)]
        while queue:
            cost, spot, coach, alley = heapq.heappop(queue)
            if cost > best[(spot, coach, alley)]:
                continue
            arrival[spot] = min(arrival[spot], cost)
            for to, c, a, spaces in self._moves(spot, held, coach, alley):
                _push(queue, best, (to, c, a), cost + spaces)
        return arrival

    def nextSpots(self, start: int, held: frozenset[str], tokens) -> set[int]:
        """Where Jack can be after his next turn: a normal move, or an alley or a whole coach ride his tokens allow."""
        coach = tokens.coach if tokens.canTakeCoach else 0
        return {to for to, _, _, _ in self._moves(start, held, coach, tokens.alley)}

    def _moves(self, spot: int, held: frozenset[str], coach: int, alley: int):
        """(where to, coach tokens left, alley tokens left, track spaces) for each move from `spot`."""
        board = self.board
        moves = [(to, coach, alley, 1) for to in board.normalMoves(spot, held)]
        if alley > 0:
            moves += [(to, coach, alley - 1, 1) for to in board.alleyDestinations[spot]]
        if coach > 0:
            for first in board.coachFirstLegs(spot):
                moves += [(to, coach - 1, alley, 2) for to in board.coachSecondLegs(first, spot)]
        return moves


def _push(queue, best, state, cost) -> None:
    if cost < best.get(state, NO_WAY) and cost < NO_WAY:
        best[state] = cost
        heapq.heappush(queue, (cost, *state))
