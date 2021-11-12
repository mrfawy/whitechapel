def getDummyGameState(game):
    gameState = {
        "id": "123",
        "possibleHideout": ['n15', 'n17'],
        "night": {
            'current': 2,
            "kills": list(set(game.kills)),
            "clues": list(set(game.clues)),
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
