import gym
from gym import spaces
from gym.spaces import MultiDiscrete,Discrete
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
#Belief state: (movesleft,jackStart,jackGoal,jackLocation,policeLoc) |S|=20*8*195*195*234=7.3M states 

class ChapelMdpSingleEnv(InvalidActionEnvDiscrete):

    def __init__(self,delay=0.0):
        super(ChapelMdpSingleEnv, self).__init__()

        self.delay=delay

        self.jack=Jack()
        self.game = Game("id", gl.loadGraph(),policeCount=1)

        # move to
        self.action_space =Discrete(len(self.game.gPolice.nodes)) 

        # self.observation_space = spaces.MultiDiscrete([21, #Moves left
        #                                                     len(self.game.gJack.nodes),   #jack start location
        #                                                   len(self.game.gJack.nodes),   #jack location
        #                                                   len(self.game.gPolice.nodes), #police location
        

        self.observation_space = spaces.MultiDiscrete([21 #Moves left
                                                       ,len(self.game.gJack.nodes)   #jack location
                                                       ,len(self.game.gJack.nodes)   #jack goal
                                                       ,len(self.game.gPolice.nodes) #police location
                                                    ])
        # print(self.observation_space)
    def getObservation(self):
        # obs=[self.game.getMovesLeft(), #moves left
        #     gl.nodetoIdx(self.game.gJack,self.jack.trace[0]), #jack start 
        #     gl.nodetoIdx(self.game.gJack,self.jack.trace[-1]), #jack location
        #     gl.nodetoIdx(self.game.gPolice,self.game.currentNight["police"][0]["node"]) #police location
        
        jackNode=self.game.gJack.nodes[self.jack.trace[-1]]
        policeNode=self.game.gPolice.nodes[self.game.currentNight["police"][0]["node"]]

        isLeft=float(jackNode["x"])-float(policeNode["x"])<0
        isDown=float(jackNode["y"])-float(policeNode["y"])>0

        obs=[self.game.getMovesLeft() #moves left
            # isLeft,isDown,
            ,gl.nodetoIdx(self.game.gJack,self.jack.trace[-1]) #jack location
            ,gl.nodetoIdx(self.game.gJack,self.jack.goal) #jack goal
           ,gl.nodetoIdx(self.game.gPolice,self.game.currentNight["police"][0]["node"]) #police location
        ]

        obs= np.array(obs)
        # print(f"movesLeft:{obs[0]},jackStart:{gl.idxtoNodeLabel(self.game.gJack,obs[1])},jackLoc:{gl.idxtoNodeLabel(self.game.gJack,obs[2])},policeLoc:{gl.idxtoNode(self.game.gPolice,obs[3])}, state:{self.game.currentState}")
        return obs

        
    def action_masks(self):

        mask=np.zeros(len(self.game.gPolice.nodes))
        if self.game.currentState.matches(GameStateType.HUNTING_THE_MONSTER):
            state: HuntingTheMonsterState = self.game.currentState
            mask=np.zeros(len(self.game.gPolice.nodes))
           
            for i in [gl.nodetoIdx(self.game.gPolice,adj) for adj in state.adjacentCrossings()]:
                mask[i]=1

        return mask
            

    def step(self, action):
        # print("step")
        # Takes step after fixed time
        t_end = time.time() + self.delay
        k = -1
        while time.time() < t_end:
            if k == -1:
                pass #wait
            else:
                continue
        info={}
        self.reward=-1
        self.done=False

        if self.game.turn=="jack":
            if self.game.getMovesLeft()>0:
                self.jack.step(self.game)
                if self.jack.done: #jack won :(
                    self.reward=-100
                    self.done=True
            else: #jack ran out of moves
                self.reward=100
                self.done=True

        else:
            # print("agent step..")
            if self.game.currentState.matches(GameStateType.ALARM_WHISTLES):
                fixedPolicStart="n162" # later place police randomly
                state: AlarmWhistlesState = self.game.currentState
                state.placePolice(fixedPolicStart)
                assert(state.isDone())
                self.game.changeState(state.getNextState())
                self.reward=0


            elif self.game.currentState.matches(GameStateType.HUNTING_THE_MONSTER):
                state: HuntingTheMonsterState = self.game.currentState
                #action is an index in gPolice 
                moveToSpot=gl.idxtoNode(self.game.gPolice,action)
                # print(f"action:{action}, moveToSpot:{moveToSpot}")
                state.movePolice(moveToSpot) #from move action
                assert(state.isDone())
                self.game.changeState(state.getNextState())

                if self.game.currentState.matches(GameStateType.CLUES_AND_SUSPICION):
                    self.reward=-1
                    state: CluesAndSuspicionState = self.game.currentState
                    searchableSpots=state.getAdjacentSpots()
                    # print(f"searchableSpots:{searchableSpots}")
                    for spot in searchableSpots:
                        if (self.jack.searchForJack(spot)): # jack was there at some time
                            # print("Clue Found")
                            state.searchClue(spot)
                            self.reward=1
                            if self.jack.arrestJack(spot):
                                # print("Arrest Found")
                                self.reward=100
                                self.done=True
                            break #no more search 
                        else:
                            state.searchEmpty(spot)
                    assert(state.isDone())
                    self.game.changeState(state.getNextState())

        observation=self.getObservation()
        # print(f"reward:{self.reward}")
        return observation, self.reward, self.done, info


    def reset(self):
        # print("restting")
        self.jack=Jack()
        self.game = Game("id", gl.loadGraph(),policeCount=1)
        self.game.changeState(StartMoveState(self.game))
        self.jack.step(self.game) #start move
        self.jack.step(self.game) #corpse on the side

        if self.game.currentState.matches(GameStateType.ALARM_WHISTLES):
            fixedPolicStart="n162" # later place police randomly
            state: AlarmWhistlesState = self.game.currentState
            state.placePolice(fixedPolicStart)
            if state.isDone():
                self.game.changeState(state.getNextState())
        
        return self.getObservation()

