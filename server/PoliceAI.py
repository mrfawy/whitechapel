
import numpy as np
import GraphTraversal as gt
from Game import Game
from HuntingTheMonsterState import HuntingTheMonsterState
################################################
# REF: https://towardsdatascience.com/how-to-code-the-value-iteration-algorithm-for-reinforcement-learning-8fb806e117d1


def valueIteration(state: HuntingTheMonsterState, origianlPosition, future):
    game: Game = state.game
    # Hyperparameters
    SMALL_ENOUGH = 0.0001
    GAMMA = 0.99

    # Define all states
    all_states = game.gPolice.nodes
    # Define rewards for all states
    rewards = {}
    for s in all_states:
        rewards[s] = R(s, state, origianlPosition, future)

    # Dictionnary of possible actions
    actions = {s: state.adjacentCrossings(s) for s in all_states}
    # Define an initial policy
    policy = {}
    for s in actions.keys():
        policy[s] = np.random.choice(actions[s])

    # Define initial value function
    V = {}
    for s in all_states:
        V[s] = 0
    iteration = 0
    while True:
        biggest_change = 0
        for s in all_states:
            if s in policy:

                old_v = V[s]
                new_v = 0

                for a in actions[s]:
                    nxt = a
                    v = rewards[s] + (GAMMA * V[nxt])
                    if v > new_v:  # Is this the best action so far? If so, keep it
                        new_v = v
                        policy[s] = a

        # Save the best of all actions for the state
                V[s] = new_v
                biggest_change = max(biggest_change, np.abs(old_v - V[s]))

    # See if the loop should stop now
        if biggest_change < SMALL_ENOUGH:
            break
        iteration += 1

    print(f"iter#:{iteration}")
    return policy


def movePoliceAI(state: HuntingTheMonsterState):
    game: Game = state.game
    rewards = game.cache['critical']
    police = state.nextUnmovedPolice()
    s = police["node"]
    policy = valueIteration(state, s, state.future)
    a = policy[police["node"]]
    state.movePolice(a)


def R(s, state: HuntingTheMonsterState, originalState, future):
    game = state.game
    # state distance l adjust the rewards into future l steps
    l = gt.shortestPathLen(game.gPolice, originalState, s)
    if l > 1 and l <= len(future):
        rewards = {i["node"]: i["score"] for i in future[l-1]}
    else:
        # change shape of rewards
        rewards = {i["node"]: i["score"] for i in game.cache['critical']}

    # if placed police already, reduce the reward as it'll be already optained by the other police, find next best crossing
    prevPoliceIndex = game.getPoliceList().index(state.nextUnmovedPolice())
    if prevPoliceIndex > 0:
        for p in range(prevPoliceIndex):
            for v in gt.getAdjacentSpotsFromCrossing(
                    game.g, game.getPoliceList()[p]["node"]):
                rewards[v] = 0

    crossReward = 0
    for spot in gt.getAdjacentSpotsFromCrossing(game.g, s):
        if spot in rewards:
            crossReward += rewards[spot]

    return crossReward
