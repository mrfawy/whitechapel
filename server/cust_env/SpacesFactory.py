import gymnasium.spaces as spaces


class SpacesFactory:
    def __init__(self):
        super(SpacesFactory, self).__init__()

    def getJackActionSpace(self) -> spaces.Dict:
        jackSpot_num = 195
        policeSpot_num = 300
        sp = spaces.Dict(
            {
                "noop": spaces.Discrete(1),
                "mveTo": spaces.Discrete(jackSpot_num),
            }
        )
        return sp

    def getPoliceActionSpace(self) -> spaces.Dict:
        jackSpot_num = 195
        policeSpot_num = 300
        sp = spaces.Dict(
            {
                "noop": spaces.Discrete(1),
                "search": spaces.Discrete(1),
                "arrest": spaces.Discrete(1),
                "moveTo": spaces.Discrete(policeSpot_num),
            }
        )
        return sp

    def getJackObservationSpace(self) -> spaces.Dict:
        jackSpot_num = 195
        policeSpot_num = 300
        sp = spaces.Dict(
            {
                "observation": spaces.Dict(
                    {
                        "night": spaces.Discrete(4),
                        "move": spaces.Discrete(20),
                        "jackLoc": spaces.Discrete(jackSpot_num),
                        "jackGoal": spaces.Discrete(jackSpot_num),
                        "policeLoc": spaces.MultiDiscrete([policeSpot_num] * 5),
                    }
                ),
                "action_mask": spaces.Box(0, 1, (), dtype=np.int16),
            }
        )
        return sp

    def getPoliceObservationSpace(self) -> spaces.Dict:
        jackSpot_num = 195
        policeSpot_num = 300
        sp = spaces.Dict(
            {
                "observation": spaces.Dict(
                    {
                        "night": spaces.Discrete(4),
                        "move": spaces.Discrete(20),
                        "jackLocBelief": spaces.Box(0, 1, (jackSpot_num,)),
                        "jackgoalBelief": spaces.Box(0, 1, (jackSpot_num,)),
                        "activeSpot": spaces.Discrete(
                            jackSpot_num + 1
                        ),  # to search/arrest +1, if no spot selected
                        "activeMember": spaces.Discrete(5),
                        "policeLoc": spaces.MultiDiscrete([policeSpot_num] * 5),
                    }
                ),
                "action_mask": spaces.Box(0, 1, (), dtype=np.int16),
            }
        )
        return sp
