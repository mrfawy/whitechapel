import random


def getNightSpecs():

    res = [
        {
            "id": 1,
            "maxKills": 1,
            "maxCoach": 3,
            "maxAlley": 2,
        },
        {
            "id": 2,
            "maxKills": 1,
            "maxCoach": 2,
            "maxAlley": 2,
        },
        {
            "id": 3,
            "maxKills": 1, #UNCOMMENT TO MAKE IT 2 for 3rd night!
            "maxCoach": 2,
            "maxAlley": 1,
        },
        {
            "id": 4,
            "maxKills": 1,
            "maxCoach": 1,
            "maxAlley": 1,
        }

    ]
    return res


def getPoliceMembers():
    return ["red", "blue", "yellow", "green", "maroon"]


def getRandomPoliceHead():
    return random.choice(getPoliceMembers())


def getDefaultPolice(policeCount):
    x = [{"id": p, "node": ""} for p in getPoliceMembers()]
    return random.sample(x,policeCount)


def getDefaultMoves():

    allmoves = ["V", "IV", "III", "II", "I"]
    allmoves.extend([str(i) for i in range(1, 16)])

    res = [{"id": m, "type": "normal", "hasJack": False,
           # , "searches": {
            #     [
            #               {'police': 'red',
            #                'findings': [
            #                    {
            #                        'node': 'n15',
            #                        'foundClue': True
            #                    }
            #                ]
            #                },
            #               {'police': 'blue',
            #                'findings': [
            #                    {
            #                          'node': 'n15',
            #                    }
            #                ]
            #                }
            #               ]
            # }

            } for m in allmoves]

    return res
