import gym
from gym import spaces
from gym.spaces import MultiDiscrete, Discrete, Box, Dict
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

# Belief state: (movesleft,jackStart,jackGoal,jackLocation,policeLoc) |S|=20*8*195*195*234=7.3M states


class ChapelPoliceEnv(gym.Env):
    def __init__(self, conf):
        self.delay = 0.0
        self.img = np.zeros((500, 500, 3), dtype="uint8")

        self.policeCount = 5
        self.game = Game("id", gl.loadGraph(), policeCount=self.policeCount)
        self.jack = None

        # move to
         # move to
        self.action_space = MultiDiscrete(
            [
                len(self.game.gPolice.nodes),
                len(self.game.gPolice.nodes),
                len(self.game.gPolice.nodes),
                len(self.game.gPolice.nodes),
                len(self.game.gPolice.nodes),
            ]
        )

        self.jackGraphLen = len(self.game.gJack.nodes)
        self.policeGraphLen = len(self.game.gPolice.nodes)

        self.real_obs_space = Box(
            low=0,
            high=1,
            shape=(
                self.jackGraphLen  # jack start
                + self.jackGraphLen  # jack belief location
                + self.jackGraphLen  # jack belief goal
                + self.policeGraphLen,  # police location
            ),
        )
        self.observation_space = Dict(
            {
                "action_mask": Box(
                    0,
                    1,
                    shape=(
                        len(self.game.getPoliceList()) * len(self.game.gPolice.nodes),
                    ),
                ),
                "observations": self.real_obs_space,
            }
        )

    def getObservation(self):

        jackStart = np.zeros(self.jackGraphLen)  # jack start
        for k in self.game.kills:
            jackStart[gl.nodetoIdx(self.game.gJack, k)] = 1  # jack start

        jackbeliefLoc = np.zeros(self.jackGraphLen)
        for c in self.game.getCandidates():
            jackbeliefLoc[gl.nodetoIdx(self.game.gJack, c["node"])] = c["score"]

        jackbeliefTarget = np.zeros(len(self.game.gJack.nodes))
        for h in self.game.hideouts:
            jackbeliefTarget[gl.nodetoIdx(self.game.gJack, h)] = 1

        policeLoc = np.zeros(len(self.game.gPolice.nodes))
        for p in [p["node"] for p in self.game.getPoliceList() if p["node"]]:
            policeLoc[gl.nodetoIdx(self.game.gPolice, p)] = 1  # police location

        obs = np.concatenate((jackStart, jackbeliefLoc, jackbeliefTarget, policeLoc))

        obs = np.array(obs, np.float32)
        # print(obs)
        # print(f"movesLeft:{obs[0]},jackStart:{gl.idxtoNodeLabel(self.game.gJack,obs[1])},jackLoc:{gl.idxtoNodeLabel(self.game.gJack,obs[2])},policeLoc:{gl.idxtoNode(self.game.gPolice,obs[3])}, state:{self.game.currentState}")

        return {
            "action_mask": self.action_masks(),
            "observations": obs,
        }

    def action_masks(self):

        mask = np.zeros(len(self.game.getPoliceList()) * len(self.game.gPolice.nodes))
        if self.game.currentState.matches(GameStateType.HUNTING_THE_MONSTER):
            state: HuntingTheMonsterState = self.game.currentState

            mask = list()
            for police in self.game.getPoliceList():
                action = np.zeros(len(self.game.gPolice.nodes))

                for i in [
                    gl.nodetoIdx(self.game.gPolice, adj)
                    for adj in state.adjacentCrossings(police["node"])
                ]:
                    action[i] = 1
                mask.append(action)

        mask = np.array(mask).flatten()

        return mask

    def step(self, action):
        # print("step")
        # Takes step after fixed time
        t_end = time.time() + self.delay
        k = -1
        while time.time() < t_end:
            if k == -1:
                k = cv2.waitKey(125)
            else:
                continue
        self.reward = -1
        self.done = False

        if self.game.turn == "jack":
            self.jack.step(self.game)
            if self.jack.done:
                if self.jack.win:  # jack won
                    self.reward = -10
                else:  # jack ran out of moves
                    self.reward = 100
                    self.done = True
                self.jack.reset()
            if self.game.gameOver:
                self.reward = -100
                self.done = True

        else:
            # print("agent step..")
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
                self.reward = 0

            elif self.game.currentState.matches(GameStateType.HUNTING_THE_MONSTER):
                state: HuntingTheMonsterState = self.game.currentState
                for i in range(len(self.game.getPoliceList())):
                    # action is an index in gPolice
                    moveToSpot = gl.idxtoNode(self.game.gPolice, int(action[i]))
                    state.movePolice(moveToSpot)  # from move action
                assert state.isDone()
                self.game.changeState(state.getNextState())

                if self.game.currentState.matches(GameStateType.CLUES_AND_SUSPICION):
                    state: CluesAndSuspicionState = self.game.currentState
                    self.reward = -1
                    candidateOld = len(self.game.getCandidates())
                    while not self.done and not state.isDone():
                        searchableSpots = state.getAdjacentSpots()
                        # print(f"searchableSpots:{searchableSpots}")
                        for spot in searchableSpots:
                            if self.jack.searchForJack(
                                spot
                            ):  # jack was there at some time
                                # print("Clue Found")
                                state.searchClue(spot)
                                self.reward += 5
                                if self.jack.arrestJack(spot):
                                    # print("Arrest Found")
                                    self.reward += 100
                                    self.done = True
                                    # state.done()
                                    # break #no more search
                            else:
                                state.searchEmpty(spot)
                    candidateNew = len(self.game.getCandidates())
                    candidateCoverRatio = candidateNew / candidateOld
                    self.reward += candidateCoverRatio
                    if not self.done:
                        assert state.isDone()
                        self.game.changeState(state.getNextState())

        observation = self.getObservation()
        info = self.game.currentNight
        # print(f"done:{self.done} , reward:{self.reward} , info:{info}")
        # self.render()
        return observation, self.reward, self.done, info

    def reset(self):
        # print("restting")
        self.game = Game("id", gl.loadGraph(), policeCount=5)
        self.jack = Jack(self.game)
        # self.jack.step(self.game) #start move
        # self.jack.step(self.game) #corpse on the side

        if self.game.currentState.matches(GameStateType.ALARM_WHISTLES):
            fixedPolicStart = "n162"  # later place police randomly
            state: AlarmWhistlesState = self.game.currentState
            state.placePolice(fixedPolicStart)
            if state.isDone():
                self.game.changeState(state.getNextState())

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

    def render(self, mode="human"):
        self.delay = 0.5

        self.img = np.zeros((500, 500, 3), dtype="uint8")
        obs = self.getObservation()

        candidates = obs[self.jackGraphLen : 2 * self.jackGraphLen]
        candidatesIdx = np.asarray(candidates > 0).nonzero()[0]
        for c in candidatesIdx:
            clr = candidates[c] / self.game.kSteps * 255
            self.renderLoc(
                self.game.gJack.nodes[gl.idxtoNode(self.game.gJack, c)], (clr, clr, clr)
            )

        jackStart = self.game.g.nodes[
            gl.idxtoNode(self.game.gJack, np.argmax(obs[: self.jackGraphLen]))
        ]
        self.renderLoc(jackStart, (0, 0, 255))

        jackbeliefTarget = obs[2 * self.jackGraphLen : 3 * self.jackGraphLen]
        jackbeliefTargetIdx = np.asarray(jackbeliefTarget == 1).nonzero()[0]
        for t in jackbeliefTargetIdx:
            self.renderLoc(
                self.game.gJack.nodes[gl.idxtoNode(self.game.gJack, t)], (0, 255, 0)
            )

        policeLocations = np.asarray(obs[3 * self.jackGraphLen :] == 1).nonzero()[0]
        for idx in policeLocations:
            policeLoc = self.game.g.nodes[gl.idxtoNode(self.game.gPolice, idx)]
            self.renderLoc(policeLoc, (255, 0, 0))

        if self.jack.trace:
            jackLoc = self.game.g.nodes[self.jack.trace[-1]]
            self.renderLoc(jackLoc, (0, 255, 255))

        for clue in self.game.clues:
            self.renderLoc(self.game.g.nodes[clue], (212, 127, 255))

        if self.game.currentNight:
            text = f"{self.game.currentNight['id']}:{self.game.turn}"
            cv2.putText(
                self.img, text, (400, 20), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255)
            )

        cv2.imshow("a", self.img)

    def close(Self):
        cv2.destroyAllWindows()
