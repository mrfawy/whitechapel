def getNightSpecs():

    res = [
        {
            "id": 1,
            "maxkills": 1,
            "maxcoach": 3,
            "maxalley": 2,
        },
        {
            "id": 2,
            "maxkills": 1,
            "maxcoach": 2,
            "maxalley": 2,
        },
        {
            "id": 3,
            "maxkills": 2,
            "maxcoach": 2,
            "maxalley": 1,
        },
        {
            "id": 4,
            "maxkills": 2,
            "maxcoach": 1,
            "maxalley": 1,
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
                "id": 'brown',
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
