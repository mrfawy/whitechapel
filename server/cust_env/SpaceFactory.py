import gymnasium.spaces as spaces
import numpy as np

import gymnasium.spaces.utils as su


class SpaceFactory:
    def __init__(self):
        super(SpaceFactory, self).__init__()

    def getJackActionSpace(self):
        jackSpot_num = 195
        sp = spaces.Discrete(jackSpot_num + 1)  # noop or move
        return sp

    def getPoliceActionSpace(self):
        policeSpot_num = 300
        sp = spaces.Discrete(policeSpot_num + 3)  # noop,seach,arrest, or move
        return sp

    def getJackObservationSpace(self):
        jackSpot_num = 195
        policeSpot_num = 300
        maskLen = len(su.flatten_space(self.getJackActionSpace()).sample())
        sp = spaces.Dict(
            {
                "night": spaces.Discrete(4),
                "move": spaces.Discrete(20),
                "jackLoc": spaces.Discrete(jackSpot_num),
                "jackGoal": spaces.Discrete(jackSpot_num),
                "policeLoc": spaces.MultiDiscrete([policeSpot_num] * 5),
            }
        )

        action_mask = spaces.Box(0, 1, (maskLen,), dtype=np.int16)

        return sp, action_mask

    def getPoliceObservationSpace(self):
        jackSpot_num = 195
        policeSpot_num = 300

        maskLen = len(su.flatten_space(self.getPoliceActionSpace()).sample())
        sp = spaces.Dict(
            {
                "night": spaces.Discrete(4),
                "move": spaces.Discrete(20),
                "jackLocBelief": spaces.Box(0, 1, (jackSpot_num,)),
                "jackgoalBelief": spaces.Box(0, 1, (jackSpot_num,)),
                "activeSpot": spaces.Discrete(
                    jackSpot_num + 1
                ),  # to search/arrest +1, if no spot selected
                "activeMember": spaces.Discrete(1 + 5),  # no active
                "policeLoc": spaces.MultiDiscrete([policeSpot_num] * 5),
            }
        )
        action_mask = spaces.Box(0, 1, (maskLen,), dtype=np.int16)

        return sp, action_mask
