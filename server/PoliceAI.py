
from copy import deepcopy
import GameConfig
from montecarlo.montecarlo import MonteCarlo
from montecarlo.node import Node
import GraphTraversal as gt
from HuntingTheMonsterState import HuntingTheMonsterState
from CluesAndSuspicionState import CluesAndSuspicionState


def movePoliceAI(state: HuntingTheMonsterState):
    applyMoveVector(state, montCarloSearch(state))


# REF: https://pypi.org/project/imparaai-montecarlo/
def montCarloSearch(state):
    state.behindStep = 0
    montecarlo = MonteCarlo(Node(state))
    montecarlo.child_finder = child_finder
    montecarlo.node_evaluator = node_evaluator
    bestMoveVector = montecarlo.simulate(GameConfig.MONT_CARLO_ITERATIONS)
    print(f"bestMoveVector:{bestMoveVector}")
    return bestMoveVector


def child_finder(node, mntc):
    # don't expand after max moves behind
    if node.state.behindStep >= GameConfig.MAX_BEHIND_JACK_TO_LOSE:
        return
    s = [p["node"] for p in node.state.game.getPoliceList()]
    possibleMoves = buildStateVector(s, [], deepcopy(node.state), [])
    for move in possibleMoves:
        # or however you want to construct the child's state
        child = Node(deepcopy(node.state))
        applyMoveVector(child.state, move)
        if not child.state.isDone():
            print(f"not done after move!!!:{move}")
        else:
            child.state.game.changeState(child.state.getNextState())
            searchClueState: CluesAndSuspicionState = child.state.game.currentState
            searchClueState.markAllSearchableSpotsAsEmpty()
            child.state.behindStep = child.state.behindStep+1
            node.add_child(child)


def node_evaluator(node, mntc):
    # if node.state.behindStep >= GameConfig.MAX_BEHIND_JACK_TO_LOSE:
    #     return -1

    print(f"node_eval:{node.state.behindStep}")

    if not node.state.game.getCandidates():
        return 1
    else:
        return -1


def buildStateVector(s, l, state, res):
    if not s:
        res.append(l)
        return

    adj = state.adjacentCrossings(s[0])
    state.movePolice(s[0])
    import random
    # fix later, not all moves for now
    for ai in random.sample(adj, 5):
        if ai not in l:
            buildStateVector(s[1:], l+[ai], deepcopy(state), res)
    return res


def applyMoveVector(state, moves):
    for m in moves:
        state.movePolice(m)
