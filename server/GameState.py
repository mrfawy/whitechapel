def getDummyGameState(game):
    gameState = {
        "id": game.id,
        "gameOver": game.gameOver,
        "hideouts": game.hideouts,
        "night": {
            'current': game.currentNight,
            "kills": list(set(game.kills)),
            "clues": list(set(game.clues)),
        }

    }
    return gameState
