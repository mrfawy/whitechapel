def getDummyGameState(game):
    gameState = {
        "id": "123",
        "gameOver": game.gameOver,
        "possibleHideout": ['n15', 'n17'],
        "night": {
            'current': game.currentNight,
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
            "moves": game.moves
        }

    }
    return gameState
