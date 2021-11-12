def getDummyGameState():
    gameState = {
        "id": "123",
        "possibleHideout": ['n15', 'n17'],
        "night": {
            'current': 2,
            "kills": ['n74', 'n78'],
            "clues": ['n88', 'n92', 'n94'],
            "police": {
                "head": 'red',
                "positions":
                [
                    {
                        "id": 'red',
                        "node": "n41"
                    },

                    {
                        "id": 'blue',
                        "node": "n43"
                    }
                ]
            },
            "moves": [
                {'id': 'III', 'type': 'start'},
                {'id': 'II', 'type': 'normal'},
                {'id': 'I', 'type': 'alley'},
                {'id': '1', 'type': 'normal'},
                {'id': '3',
                 'type': 'coach',
                 'hasJack': True,
                 "searches": [
                     {'police': 'red',
                      'findings': [
                         {
                             'node': 'n15',
                             'foundClue': True
                         }
                      ]
                      },
                     {'police': 'blue',
                         'findings': [
                             {
                                 'node': 'n15',
                             }
                         ]
                      }
                 ]
                 },
                {'id': '2', 'type': 'coach'},
                {'id': '3', 'type': 'alley'},
            ],
        }

    }
    return gameState
