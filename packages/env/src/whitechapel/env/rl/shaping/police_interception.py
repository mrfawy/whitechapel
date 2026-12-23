import math

import numpy as np

from whitechapel.env.components.graph.board_loader import loadBoard
from whitechapel.env.engine import Engine
from whitechapel.env.rl.game_facts import hideoutSpot, jackSpot
from whitechapel.env.rl.shaping.jack_routes import JackRoutes
from whitechapel.env.rl.shaping.police_block import SLACK_SCALE
from whitechapel.env.rl.shaping.shaper import Shaper
from whitechapel.env.rl.side import Side

OFFICER_MOVE = 2  # crossings an officer moves a turn (rulebook p. 16)


class PoliceInterception(Shaper):
    """Police: can the formation cut every way home ahead of Jack? The spots on
    some way home within his moves left that an officer can stand next to
    before he gets there are the police's; phi = sigmoid(-slack / SLACK_SCALE),
    the slack his moves left minus the fewest he needs to get home avoiding
    them (JackRoutes), so a detour around one well-placed officer counts
    against the formation (doc/stalled-learning.md, "formation potentials")."""

    side = Side.police
    name = "policeIntercept"

    def __init__(self, weight: float):
        super().__init__(weight)
        board = loadBoard()
        self.routes, self.spots, self.reach = JackRoutes(board), board.spotDistances, board.crossingDistances

    def potential(self, game: Engine) -> float:
        facade = game.trackingFacade
        jack, home, officers = jackSpot(game), hideoutSpot(game), facade.policeLocations()
        held, tokens = frozenset(o.id for o in officers), facade.tokens()
        arrives = self.routes.earliestArrival(jack, held, tokens)
        viable = arrives + self.spots[:, home] <= tokens.movesLeft
        policeTurns = np.min([np.ceil(self.reach[o.idx] / OFFICER_MOVE) for o in officers], axis=0)
        police = frozenset(int(i) for i in np.flatnonzero(viable & (policeTurns <= arrives) & (arrives > 0)))
        needed = self.routes.fewestMovesHome(jack, home, held, tokens, avoid=police)
        return 1 / (1 + math.exp(-max(-50.0, min(50.0, -(tokens.movesLeft - needed) / SLACK_SCALE))))
