import gym
from gym import spaces
from gym.spaces import MultiDiscrete,Discrete,Box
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

#Belief state: (movesleft,jackStart,jackGoal,jackLocation,policeLoc) |S|=20*8*195*195*234=7.3M states 

class ChapelMdpSingleEnv(InvalidActionEnvDiscrete):

    def __init__(self):
        super(ChapelMdpSingleEnv, self).__init__()

        self.delay=0.0
        self.img = np.zeros((500,500,3),dtype='uint8')

        self.game = Game("id", gl.loadGraph(),policeCount=1)
        self.jack=None

        # move to
        self.action_space =Discrete(len(self.game.gPolice.nodes)) 

        # self.observation_space = spaces.MultiDiscrete([21, #Moves left
        #                                                     len(self.game.gJack.nodes),   #jack start location
        #                                                   len(self.game.gJack.nodes),   #jack location
        #                                                   len(self.game.gPolice.nodes), #police location
        
        self.jackStartLen=len(self.game.gJack.nodes)   #jack start

        self.observation_space =gym.spaces.Box(low=0,high=1,shape=(
                                                      self.jackStartLen+
                                                       len(self.game.gJack.nodes)+  #jack belief location
                                                       # len(self.game.gJack.nodes)+   #jack belief goal
                                                       len(self.game.gPolice.nodes), #police location
                                                    ),dtype=np.float32)
        # print(self.observation_space.shape)

    def getObservation(self):

        # print(self.game.getCandidates())

        jackStart=np.zeros(len(self.game.gJack.nodes))   #jack start
        jackStart[gl.nodetoIdx(self.game.gJack,self.jack.trace[0])]=1 #jack start

        jackbeliefLoc=np.zeros(len(self.game.gJack.nodes))
        for c in self.game.getCandidates():
            jackbeliefLoc[gl.nodetoIdx(self.game.gJack,c["node"])] = c["score"]


        jackbeliefTarget=np.zeros(len(self.game.gJack.nodes))


        policeLoc=np.zeros(len(self.game.gPolice.nodes))
        policeLoc[gl.nodetoIdx(self.game.gPolice,self.game.currentNight["police"][0]["node"])]=1 #police location


        # obs=np.concatenate((jackStart,jackbeliefLoc,jackbeliefTarget,policeLoc))
        obs=np.concatenate((jackStart,jackbeliefLoc,policeLoc))

        obs= np.array(obs)
        # print(obs)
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
                k = cv2.waitKey(125)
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
                moveToSpot=gl.idxtoNode(self.game.gPolice,int(action))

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
                            self.reward=5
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
        # self.render()
        return observation, self.reward, self.done, info


    def reset(self):
        # print("restting")
        self.game = Game("id", gl.loadGraph(),policeCount=1)
        self.jack=Jack(self.game)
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


    def renderLoc(self,loc,color):
        cv2.circle(self.img,(int(math.floor(float(loc["x"]))/5) ,int(math.floor(float(loc["y"]))/5)) ,5,color,-1)


    def render(self, mode='human'):
        obs=self.getObservation()


        jackStart=self.game.g.nodes[gl.idxtoNode(self.game.gJack,np.argmax(obs[0:self.jackStartLen]))]

        policeLoc=self.game.g.nodes[gl.idxtoNode(self.game.gPolice,np.argmax(obs[self.jackStartLen-1:]))]

        jackGoal=self.game.g.nodes[gl.idxtoNode(self.game.gJack,obs[2])]
        self.delay=.05

        cv2.imshow('a',self.img)
        self.img = np.zeros((500,500,3),dtype='uint8')

        self.renderLoc(jackStart,(255,0,0))
        self.renderLoc(policeLoc,(0,0,255))

        for clue in self.game.clues:
          self.renderLoc(self.game.g.nodes[clue],(255,252,201))

        candidates=self.game.getCandidates()
        maxScore=max([c["score"] for c in candidates])
        for c in candidates:
            clr=c["score"]/maxScore  *255
            self.renderLoc(self.game.gJack.nodes[c["node"]],(clr,clr,clr))

            
    def close(Self):
        cv2.destroyAllWindows()
