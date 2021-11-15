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
            "maxKills": 2,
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


def getDefaultPolice():

    res = {
        "head": 'red',
        "positions":
        [
            {
                "id": 'red',
                "node": ""
            },

            {
                "id": 'blue',
                "node": ""
            },
            {
                "id": 'green',
                "node": ""
            },
            {
                "id": 'yellow',
                "node": ""
            },
            {
                "id": 'maroon',
                "node": ""
            }
        ]
    }
    return res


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
