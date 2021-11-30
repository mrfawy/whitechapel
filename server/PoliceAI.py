
# V(s)= argmax_a (R(s,a)+ gama V())

# complexity if number of possible policies poi: |a|^|s|

"""
Reward of crossing= Sum of all adj spot rewards (searchable ones)
Reward of a spot:
# paths to be eleminated
P:Prob it's on the path(=ksteps/len(navtree-sources)) * paththroughtpaths ratio
+
# paths from u->v within k-l steps : l is shortest from source to u
prob empty(1-P) * Sum

should be # paths to be eliminated?!


# paths going through u:  -> Sum for all v : dp[u][v][k-len(kill->u)]

P:Prob it's on the path(=ksteps/len(navtree-sources)) *[ #paths from x->v within k-l steps
     / #path from source to v in k steps]

Empty reward:
# paths to x  u->x (in l) * x-> v (k-l) / total #path to reach from source to every node reachable in k edges
"""

import GraphTraversal as gt
from Game import Game
from HuntingTheMonsterState import HuntingTheMonsterState
# def GreedyPolicy


def movePoliceAI(state: HuntingTheMonsterState):
    game: Game = state.game
    rewards = game.cache['critical']
    police = state.nextUnmovedPolice()
    s = [p["node"] for p in game.getPoliceList()]
    a = applyGreedyPolicy(s, state, rewards)
    print(f"a*:{a}")
    for ai in a:
        state.movePolice(ai)


def V(s, game: Game, rewards):
    crossReward = 0
    for si in s:
        for spot in gt.getAdjacentSpotsFromCrossing(game.g, si):
            reward = next(
                filter(lambda r: r["node"] == spot, rewards), None)
            if reward:
                crossReward += reward["score"]

    return crossReward


def builldStateVector(s, l, state: HuntingTheMonsterState, res):
    if not s:
        res.append(l)
        return

    for ai in state.adjacentCrossings(s[0]):
        if ai not in l:
            builldStateVector(s[1:], l+[ai], state, res)
    return res


def applyGreedyPolicy(s, state: HuntingTheMonsterState, rewards):
    max = 0
    policyAction = None
    A = builldStateVector(s, [], state, [])
    print(f"|S|:{len(A)}")
    for a in A:
        if V(a, state.game, rewards) > max:
            max = V(a, state.game, rewards)
            policyAction = a
    return policyAction
