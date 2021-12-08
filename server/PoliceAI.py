
from copy import deepcopy
import GameConfig
from montecarlo.montecarlo import MonteCarlo
from montecarlo.node import Node
import GraphTraversal as gt
from HuntingTheMonsterState import HuntingTheMonsterState
from CluesAndSuspicionState import CluesAndSuspicionState
from Game import Game


class PoliceMove():
    def __init__(self, targetSpots, policePositions, step):
        self.step = step
        self.targetSpots = targetSpots
        self.policePositions = policePositions


def movePoliceAI(state: HuntingTheMonsterState):
    applyMoveVector(state, montCarloSearch(state))


# REF: https://pypi.org/project/imparaai-montecarlo/
def montCarloSearch(state):
    game: Game = state.game
    targetSpots = [s["node"] for s in game.cache['critical']]
    startPolicePos = [p["node"] for p in game.getPoliceList()]
    root: PoliceMove = PoliceMove(targetSpots, startPolicePos, 0)
    montecarlo = MonteCarlo(Node(root))
    montecarlo.gBoard = game.g
    montecarlo.gJAck = game.gJack
    montecarlo.gPolice = game.gPolice
    montecarlo.child_finder = child_finder
    # montecarlo.node_evaluator = node_evaluator
    montecarlo.simulate(GameConfig.MONT_CARLO_ITERATIONS)
    bestMove: PoliceMove = montecarlo.make_choice().state
    print(f"bestMoveVector:{bestMove.policePositions}")
    return bestMove.policePositions


def child_finder(node, mntc: MonteCarlo):
    state: PoliceMove = node.state
    # simulate rollout, simply the expected score
    node.update_win_value(node_evaluator(node, mntc))

    # don't expand after max moves behind
    if state.step == GameConfig.MAX_BEHIND_JACK_TO_LOSE:
        # print("terminal")
        return

    # print(f"expanding:{state.step}:{state.policePositions}")
    possibleMoves = buildStateVector(
        state.policePositions, [], mntc.gPolice, [])
    import random
    for move in random.sample(possibleMoves, int(len(possibleMoves)/2)):
        child = Node(deepcopy(state))
        child.state.step = state.step+1
        child.state.policePositions = move

        # select next move to explore uniformly
        child.policy_value = 1/len(possibleMoves)
        node.add_child(child)


def node_evaluator(node, mntc):

    state: PoliceMove = node.state
    if state.step >= GameConfig.MAX_BEHIND_JACK_TO_LOSE:
        score = -10
    else:
        # check which target would be covered by the current position
        spotsCovered = []
        for pos in state.policePositions:
            spotsCovered.extend(
                gt.getAdjacentSpotsFromCrossing(mntc.gBoard, pos))

        score = len(state.targetSpots) - \
            len([t for t in state.targetSpots if t not in spotsCovered])

        # gamma = .9
        # import math
        # score = math.pow(gamma, state.step)*score

    # print(f"node_eval:{state.step}:{state.policePositions} ={score}")

    return score


def buildStateVector(s, l, gPolice, res):
    if not s:
        res.append(l)
        return

    adj = gt.getAdjacentCrossingsFromCrossing(gPolice, s[0])
    for ai in adj:
        if ai not in s[1:] and ai not in l:
            buildStateVector(s[1:], l+[ai], gPolice, res)
    return res


def applyMoveVector(state, moves):
    for m in moves:
        state.movePolice(m)
