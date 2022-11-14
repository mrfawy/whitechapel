import gym
from ray.rllib.env.multi_agent_env import MultiAgentEnv
from gym import spaces
from gym.spaces import MultiDiscrete, Discrete, Box, Dict, MultiBinary
import numpy as np
from sb3_contrib.common.envs import InvalidActionEnvDiscrete
import time
import GraphLoader as gl
from Game import Game
from StartMoveState import StartMoveState
import NavTree as nt
from Jack import Jack
from GameStateType import GameStateType
from AlarmWhistlesState import AlarmWhistlesState
from HuntingTheMonsterState import HuntingTheMonsterState
from CluesAndSuspicionState import CluesAndSuspicionState
import cv2
import math

import gym.spaces as spaces

# Belief state: (movesleft,jackStart,jackGoal,jackLocation,policeLoc) |S|=20*8*195*195*234=7.3M states


class ChapelPoliceEnv(MultiAgentEnv):
    def __init__(self, conf):
        self.delay = 0.0
        self.img = np.zeros((500, 500, 3), dtype="uint8")

        self.policeCount = 5
        self.game = Game("id", gl.loadGraph(), policeCount=self.policeCount)
        self.jack = None

        # move to

        self.jackGraphLen = len(self.game.gJack.nodes)
        self.policeGraphLen = len(self.game.gPolice.nodes)

        self.jackPositionSpace = Discrete(self.jackGraphLen)

        self.policeLocationsSpace = MultiDiscrete(
            [
                self.policeGraphLen,
                self.policeGraphLen,
                self.policeGraphLen,
                self.policeGraphLen,
                self.policeGraphLen,
            ]
        )

        self.jackObserationSpace = Dict(
            {
                "jackStart": self.jackPositionSpace,
                "jackLocation": self.jackPositionSpace,
                "jackTarget": self.jackPositionSpace,
                "policeLocations": self.policeLocationsSpace,
            }
        )
        self.jackActionSpace = Discrete(
            self.jackGraphLen
        )  # where to move one step, later add special moves
        self.jackMaskedObservationSpace = Dict(
            {
                "action_mask": MultiBinary(self.jackGraphLen),
                "observations": spaces.flatten_space(self.jackObserationSpace),
            }
        )

        self.policeObservationSpace = Dict(
            {
                "jackStart": self.jackPositionSpace,
                "clues": MultiBinary(self.jackGraphLen),
                # "jackBeliefLocation": Box(0, 1, shape=(self.jackGraphLen,)),
                "jackBeliefGoal": MultiBinary(self.jackGraphLen),
                "myPoliceLocation": Discrete(self.policeGraphLen),
                "policeLocations": self.policeLocationsSpace,
            }
        )

        self.policeActionSpace = Discrete(len(self.game.gPolice.nodes))  # move to
        self.policeMaskedObservationSpace = Dict(
            {
                "action_mask": MultiBinary(len(self.game.gPolice.nodes)),
                "observations": spaces.flatten_space(self.policeObservationSpace),
            }
        )
        self.reset()

    def getJackObservation(self):
        jackStart = 0
        for k in self.game.kills:
            jackStart = gl.nodetoIdx(self.game.gJack, k)  # jack start

        jackLocation = 0
        if self.jack.trace:
            jackLocation = gl.nodetoIdx(
                self.game.gJack, self.jack.trace[-1]
            )  # jack loc

        jackGoal = 0  # jack goal
        if self.jack.path:
            jackGoal = gl.nodetoIdx(self.game.gJack, self.jack.path[-1])  # jack goal

        policeAgentLoc = np.array([0, 0, 0, 0, 0])
        i = 0
        for p in [p for p in self.game.getPoliceList() if p["node"]]:
            idx = gl.nodetoIdx(self.game.gPolice, p["node"])
            policeAgentLoc[i] = idx  # police location
            i += 1

        obs = {
            "jackStart": jackStart,
            "jackLocation": jackLocation,
            "jackTarget": jackGoal,
            "policeLocations": policeAgentLoc,
        }
        # print(obs)

        obs = spaces.flatten(self.jackObserationSpace, obs)
        return {
            "action_mask": self.action_masks("jack"),
            "observations": obs,
        }

    def getPoliceObservation(self, agentId):
        jackStart = 0  # jack start
        for k in self.game.kills:
            jackStart = gl.nodetoIdx(
                self.game.gJack, k
            )  # jack start TODO: fix when 2 kills exists

        clues = np.zeros(self.jackGraphLen)
        for c in self.game.clues:
            clues[gl.nodetoIdx(self.game.gJack, c)] = 1

        jackbeliefLoc = np.zeros(self.jackGraphLen)
        for c in self.game.getCandidates():
            jackbeliefLoc[gl.nodetoIdx(self.game.gJack, c["node"])] = c["score"]

        jackbeliefGoal = np.zeros(self.jackGraphLen)
        for h in self.game.hideouts:
            jackbeliefGoal[gl.nodetoIdx(self.game.gJack, h)] = 1

        myPoliceLocation = 0
        policeAgentLoc = np.array([0, 0, 0, 0, 0])
        i = 0
        for p in [p for p in self.game.getPoliceList() if p["node"]]:
            idx = gl.nodetoIdx(self.game.gPolice, p["node"])
            if p["id"] == agentId:
                myPoliceLocation = idx
            policeAgentLoc[i] = idx  # police location
            i += 1

        obs = {
            "jackStart": jackStart,
            "clues": clues,
            # "jackBeliefLocation": jackbeliefLoc,
            "jackBeliefGoal": jackbeliefGoal,
            "myPoliceLocation": myPoliceLocation,
            "policeLocations": policeAgentLoc,
        }
        # print(obs)

        # flatten as box

        obs = spaces.flatten(self.policeObservationSpace, obs)
        return {
            "action_mask": self.action_masks(agentId),
            "observations": obs,
        }

    def getObservation(self):
        obs = {}

        jackObs = self.getJackObservation()
        policeObs = {}
        for p in self.game.getPoliceList():
            policeObs[p["id"]] = self.getPoliceObservation(p["id"])

        if self.game.turn == "jack":
            obs["jack"] = jackObs
        else:
            obs[self.game.turn] = policeObs[self.game.turn]

        return obs

    def action_masks(self, agentId):

        # later TODO apply correct mask for coach and alley
        if agentId == "jack":
            if self.game.currentState.matches(GameStateType.ESCAPE_IN_THE_NIGHT):
                mask = np.zeros(len(self.game.gJack.nodes))
                if self.jack.trace:
                    normalAdj = nt.moveNormalAdj(
                        self.jack.trace[-1],
                        self.game.gJack,
                        self.game.g,
                        self.game.kills,
                        self.game.getPoliceList(),
                    )
                    for adj in normalAdj:
                        mask[gl.nodetoIdx(self.game.gJack, adj)] = 1

                return mask
            else:
                return np.ones(len(self.game.gJack.nodes))

        elif self.game.currentState.matches(GameStateType.HUNTING_THE_MONSTER):
            state: HuntingTheMonsterState = self.game.currentState
            policeAgent = list(
                filter(lambda p: p["id"] == agentId, self.game.getPoliceList())
            )[0]
            mask = np.zeros(len(self.game.gPolice.nodes))
            for adj in state.adjacentCrossings(policeAgent["node"]):
                mask[gl.nodetoIdx(self.game.gPolice, adj)] = 1

            return mask
        else:
            return np.ones(self.policeActionSpace.n)

    def awardPolice(self, rew, totalAmount):
        perPoliceReward = totalAmount / len(self.game.getPoliceList())
        for p in self.game.getPoliceList():
            rew[p["id"]] = perPoliceReward
        # print(f"awarding:{totalAmount} -> (x5){perPoliceReward})")
        rew["jack"] = -1 * totalAmount

    def step(self, actionDict):
        # self.render()
        assert self.game.turn in actionDict
        obs, rew, done, info = {}, {}, {}, {}

        done["__all__"] = False
        # print("step")
        # Takes step after fixed time
        t_end = time.time() + self.delay
        k = -1
        while time.time() < t_end:
            if k == -1:
                k = cv2.waitKey(125)
            else:
                continue

        self.awardPolice(rew, -1)
        if "jack" in actionDict:
            self.jack.step(actionDict, self.game)
            if self.jack.done:
                if self.jack.win:  # jack won
                    self.awardPolice(rew, -10)
                else:  # jack ran out of moves
                    self.awardPolice(rew, 100)
                    done["__all__"] = True
                self.jack.reset()
            if self.game.gameOver:
                self.awardPolice(rew, -100)
                done["__all__"] = True

        else:
            # print("agent step..")
            assert self.game.turn != "jack"
            if self.game.currentState.matches(GameStateType.ALARM_WHISTLES):
                fixedPolicStart = [
                    "n162",
                    "n151",
                    "n103",
                    "n15",
                    "n200",
                ]  # later place police randomly
                state: AlarmWhistlesState = self.game.currentState
                for i in range(len(self.game.getPoliceList())):
                    state.placePolice(fixedPolicStart[i])
                assert state.isDone()
                self.game.changeState(state.getNextState())
                self.awardPolice(rew, 0)

            elif self.game.currentState.matches(GameStateType.HUNTING_THE_MONSTER):
                state: HuntingTheMonsterState = self.game.currentState
                # action is an index in gPolice
                moveToSpot = gl.idxtoNode(self.game.gPolice, actionDict[self.game.turn])
                state.movePolice(moveToSpot)  # from move action
                if state.isDone():
                    self.game.changeState(state.getNextState())
                self.awardPolice(rew, 0)

                if self.game.currentState.matches(GameStateType.CLUES_AND_SUSPICION):
                    state: CluesAndSuspicionState = self.game.currentState
                    candidateOld = len(self.game.getCandidates())
                    while not state.isDone():
                        searchableSpots = state.getAdjacentSpots()
                        r = -1
                        for spot in searchableSpots:
                            if self.jack.searchForJack(
                                spot
                            ):  # jack was there at some time
                                # print("Clue Found")
                                state.searchClue(spot)
                                r += 5
                                if self.jack.arrestJack(spot):
                                    # print("Arrest Found")
                                    self.awardPolice(rew, 100)
                                    done["__all__"] = True
                                    # state.done()
                                    # break #no more search
                            else:
                                state.searchEmpty(spot)
                    if not done["__all__"]:
                        candidateNew = len(self.game.getCandidates())
                        candidateCoverRatio = candidateNew / candidateOld
                        assert state.isDone()
                        self.game.changeState(state.getNextState())
                        self.awardPolice(rew, r + (1 - candidateCoverRatio))

        obs = self.getObservation()
        if "jack" in obs:
            info["jack"] = self.game.currentNight
        if "poice" in obs:
            info["police"] = self.game.currentNight
        # print(f"done:{self.done} , reward:{self.reward} , info:{info}")
        # self.render()

        return obs, rew, done, info

    def reset(self):
        # print("restting")
        self.game = Game("id", gl.loadGraph(), policeCount=self.policeCount)
        self.jack = Jack(self.game, fromPolicy=True)  # jack will follow learned policy
        self.jack.step({self.game.turn: None}, self.game)  # start move
        self.jack.step({self.game.turn: None}, self.game)  # corpse on the side
        return self.getObservation()

    # color in BGR
    def renderLoc(self, loc, color):
        cv2.circle(
            self.img,
            (
                int(math.floor(float(loc["x"])) / 5),
                int(math.floor(float(loc["y"])) / 5),
            ),
            5,
            color,
            -1,
        )

    def renderPoliceLocations(self, policeLocations):
        for idx in policeLocations:
            node = gl.idxtoNode(self.game.gPolice, idx)
            policeLoc = self.game.g.nodes[node]
            police = [p for p in self.game.getPoliceList() if p["node"] == node]
            if police:
                police = police[0]
                assert police["id"] in ["red", "blue", "yellow", "green", "maroon"]
                color = None  # BGR
                if police["id"] == "red":
                    color = (0, 0, 255)
                elif police["id"] == "blue":
                    color = (255, 0, 0)
                elif police["id"] == "yellow":
                    color = (0, 255, 255)
                elif police["id"] == "green":
                    color = (0, 255, 0)
                elif police["id"] == "maroon":
                    color = (42, 42, 165)

                self.renderLoc(policeLoc, color)

    def renderAsJack(self, jackObs):

        jackStart = self.game.g.nodes[
            gl.idxtoNode(self.game.gJack, jackObs["jackStart"])
        ]
        self.renderLoc(jackStart, (0,165, 255))  #orange 	#FFA500 

        jackLoc = self.game.g.nodes[
            gl.idxtoNode(self.game.gJack, jackObs["jackLocation"])
        ]
        self.renderLoc(jackLoc, (204,255,255)) 

        jackGoal = self.game.g.nodes[
            gl.idxtoNode(self.game.gJack, jackObs["jackTarget"])
        ]
        self.renderLoc(jackGoal, (71,99, 255))  #tomato 	#FF6347 

        # police Locations
        self.renderPoliceLocations(jackObs["policeLocations"])

    def renderAsPolice(self, policeObs):

        jackStart = self.game.g.nodes[
            gl.idxtoNode(self.game.gJack, policeObs["jackStart"])
        ]
        self.renderLoc(jackStart, (0,165, 255))  #orange 	#FFA500 

        # clues
        cluesIdx = np.asarray(policeObs["clues"] == 1).nonzero()[0]
        for c in cluesIdx:
            self.renderLoc(
                self.game.gJack.nodes[gl.idxtoNode(self.game.gJack, c)],
                (80,127,255),  # coral 	#FF7F50 
            )

        #show jack location, not observable from police, but for testing purposes
        self.renderLoc(self.game.gJack.nodes[self.jack.trace[-1]],(204,255,255))

        # belief loc (hideouts)

        if "jackBeliefLocation" in policeObs:
            candidates = policeObs["jackBeliefLocation"]
            candidatesIdx = np.asarray(candidates > 0).nonzero()[0]
            for c in candidatesIdx:
                node = gl.idxtoNode(self.game.gJack, c)
                if self.jack.trace[-1] == node:
                    # mark jack locatoin in candidates as pink!
                    self.renderLoc(self.game.gJack.nodes[node], (180, 105, 225))
                else:
                    #shade based on value of candidate score
                    clr = candidates[c] * 255
                    self.renderLoc(self.game.gJack.nodes[node], (clr, clr, clr))

        # beliefGoal
        jackbeliefTarget = policeObs["jackBeliefGoal"]
        jackbeliefTargetIdx = np.asarray(jackbeliefTarget == 1).nonzero()[0]
        for t in jackbeliefTargetIdx:
            self.renderLoc(
                self.game.gJack.nodes[gl.idxtoNode(self.game.gJack, t)], (0, 255, 0)
            )

        # my police location
        myLoc = self.game.g.nodes[
            gl.idxtoNode(self.game.gPolice, policeObs["myPoliceLocation"])
        ]
        # self.renderLoc(myLoc, (255, 250,0)) #skip this for now

        # police Locations
        policeLocations = policeObs["policeLocations"]
        self.renderPoliceLocations(policeLocations)

        for clue in self.game.clues:
            self.renderLoc(self.game.g.nodes[clue], (212, 127, 255))

    def render(self, mode="human"):
        self.delay = 1

        self.img = np.zeros((500, 500, 3), dtype="uint8")
        obs = self.getObservation()
        if obs:
            # render from jack view
            for k in obs.keys():
                if k == "jack":
                    self.renderAsJack(
                        gym.spaces.unflatten(
                            self.jackObserationSpace, obs[k]["observations"]
                        )
                    )
                else:
                    self.renderAsPolice(
                        gym.spaces.unflatten(
                            self.policeObservationSpace, obs[k]["observations"]
                        )
                    )

        if self.game.currentNight:
            text = f"{self.game.currentNight['id']}:{self.game.turn},{self.game.getMovesLeft()}"

            cv2.putText(
                self.img, text, (350, 400), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255)
            )
        cv2.imshow("a", self.img)

    def close(Self):
        cv2.destroyAllWindows()
