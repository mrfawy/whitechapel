# our environement here is adapted from: https://github.com/TheAILearner/Snake-Game-using-OpenCV-Python/blob/master/snake_game_using_opencv.ipynb
import gym
from gym import spaces
import numpy as np
import cv2
import random
import time
from collections import deque
import copy

SNAKE_LEN_GOAL = 30

def collision_with_apple(apple_position, score):
    apple_position = [random.randrange(1,50)*10,random.randrange(1,50)*10]
    score += 1
    return apple_position, score

def collision_with_boundaries(snake_head):
    if snake_head[0]>=500 or snake_head[0]<0 or snake_head[1]>=500 or snake_head[1]<0 :
        return 1
    else:
        return 0

def collision_with_self(snake_position):
    snake_head = snake_position[0]
    if snake_head in snake_position[1:]:
        return 1
    else:
        return 0



class SnekEnv(gym.Env):

    def __init__(self,delay=0.0):
        super(SnekEnv, self).__init__()
        # Define action and observation space
        # They must be gym.spaces objects
        # Example when using discrete actions:
        self.action_space = spaces.Discrete(4)
        self.observation_space = spaces.MultiBinary(12)
        self.stepNumber=0
        self.delay=delay
        self.lastAction=None
        self.euclidean_dist_to_apple = None
       
    def getDistanceToApple(self):
        return np.linalg.norm(np.array(self.snake_head) - np.array(self.apple_position))

    def getObservation(self):
        appleAbove=self.apple_position[1]<self.snake_head[1]
        appleBelow=self.apple_position[1]>self.snake_head[1]
        appleLeft=self.apple_position[0]<self.snake_head[0]
        appleRight=self.apple_position[0]>self.snake_head[0]
        #can turn left
        x=copy.copy(self.snake_head)

        x[0]=self.snake_head[0]-10
        obstacleLeft=x in self.snake_position or x[0]<=0 


        x[0]=self.snake_head[0]+10
        obstacleRight=x in self.snake_position or x[0]>=500

        x=copy.copy(self.snake_head)
        x[1]=self.snake_head[1]+10
        obstacleDown=x in self.snake_position or x[1]>=500

        x[1]=self.snake_head[1]-10
        obstacleUp=x in self.snake_position or x[1]<=0

        directionUp=self.lastAction==3
        directionDown=self.lastAction==2
        directionLeft=self.lastAction==0
        directionRight=self.lastAction==1

        
        observation = [appleAbove,appleBelow,appleLeft,appleRight,obstacleLeft,obstacleRight,obstacleUp,obstacleDown,directionUp,directionDown,directionLeft,directionRight]
        observation = np.array(observation)
        return observation

    def step(self, action):

        #check if invalid action
        if self.lastAction:
            if (action==1 and self.lastAction==0) or (action==0 and self.lastAction==1) or (action==2 and self.lastAction==3) or (action==3 and self.lastAction==2):
                action=self.lastAction

        self.lastAction=action

        self.prev_actions.append(action) # to create history
        
        # Takes step after fixed time
        t_end = time.time() + self.delay
        k = -1
        while time.time() < t_end:
            if k == -1:
                k = cv2.waitKey(125)
            else:
                continue
        

        button_direction = action


        # Change the head position based on the button direction
        if button_direction == 1:
            self.snake_head[0] += 10
        elif button_direction == 0:
            self.snake_head[0] -= 10
        elif button_direction == 2:
            self.snake_head[1] += 10
        elif button_direction == 3:
            self.snake_head[1] -= 10


        # Increase Snake length on eating apple
        appleReward=0
        if self.snake_head == self.apple_position:
            self.apple_position, self.score = collision_with_apple(self.apple_position, self.score)
            self.snake_position.insert(0,list(self.snake_head))
            appleReward= 10

        else:
            self.snake_position.insert(0,list(self.snake_head))
            self.snake_position.pop()
        
        collisionReward=0
        # On collision kill the snake and print the score
        if collision_with_boundaries(self.snake_head) == 1 or collision_with_self(self.snake_position) == 1:
            collisionReward=-10
            self.done = True
        


        distanceReward=0
        euclidean_dist_to_apple = self.getDistanceToApple()
        if self.euclidean_dist_to_apple-euclidean_dist_to_apple>10:
            distanceReward=1
        else:
            distanceReward=-1


        self.reward=appleReward+collisionReward+distanceReward

        info = {}


        head_x = self.snake_head[0]
        head_y = self.snake_head[1]

        snake_length = len(self.snake_position)
        apple_delta_x = self.apple_position[0] - head_x
        apple_delta_y = self.apple_position[1] - head_y

        # create observation:
        #ref: https://towardsdatascience.com/snake-played-by-a-deep-reinforcement-learning-agent-53f2c4331d36
        #opencv start (0,0) top left: right+x , down +y

        #can turn right


        # observation = [appleAbove,appleLeft,bodyLeft,bodyRight,bodyUp,bodyDown] + list(self.prev_actions)
        observation=self.getObservation()

        return observation, self.reward, self.done, info

        return res
    
    def render(self, mode='human'):
        self.delay=.05
        cv2.imshow('a',self.img)
        self.img = np.zeros((500,500,3),dtype='uint8')
        # Display Apple
        cv2.rectangle(self.img,(self.apple_position[0],self.apple_position[1]),(self.apple_position[0]+10,self.apple_position[1]+10),(0,0,255),3)
        # Display Snake
        for position in self.snake_position:
            cv2.rectangle(self.img,(position[0],position[1]),(position[0]+10,position[1]+10),(0,255,0),3)

        if self.done:
            font = cv2.FONT_HERSHEY_SIMPLEX
            self.img = np.zeros((500,500,3),dtype='uint8')
            cv2.putText(self.img,'Your Score is {}'.format(self.score),(140,250), font, 1,(255,255,255),2,cv2.LINE_AA)
            cv2.imshow('a',self.img)
            
    def close(Self):
        cv2.destroyAllWindows()
        
    def reset(self):
        self.img = np.zeros((500,500,3),dtype='uint8')
        # Initial Snake and Apple position
        self.snake_position = [[250,250],[240,250],[230,250]]
        self.apple_position = [random.randrange(1,50)*10,random.randrange(1,50)*10]
        self.score = 0
        self.prev_button_direction = 1
        self.button_direction = 1
        self.snake_head = [250,250]

        self.prev_reward = 0.0

        self.done = False

        self.euclidean_dist_to_apple=self.getDistanceToApple()

        head_x = self.snake_head[0]
        head_y = self.snake_head[1]

        

        snake_length = len(self.snake_position)
        apple_delta_x = self.apple_position[0] - head_x
        apple_delta_y = self.apple_position[1] - head_y

        self.prev_actions = deque(maxlen = SNAKE_LEN_GOAL)  # however long we aspire the snake to be
        for i in range(SNAKE_LEN_GOAL):
            self.prev_actions.append(-1) # to create history

        # create observation:
        # observation = [head_x, head_y, apple_delta_x, apple_delta_y, snake_length] + list(self.prev_actions)
        # observation = np.array(observation,dtype=np.float32)


        return self.getObservation()
