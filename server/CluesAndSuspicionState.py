from GameState import GameState
from GameStateType import GameStateType
from Game import Game
import GraphTraversal as gt
import EscapeInTheNightState as es


class CluesAndSuspicionState(GameState):
    def __init__(self, game: Game):
        GameState.__init__(self, game, GameStateType.CLUES_AND_SUSPICION)
        self.searchedPolice = []
        self.searchableSpots = []
        self.seen = []

        self.game.turn = self.nextUnSearchedPolice()["id"]
        self.skipTurnIfnothingSearchable()
        self.game.highlightedSpots = self.getAdjacentSpots()
        self.game.highlightedEdges = self.getAdjacentEdges()

    def markAllSearchableSpotsAsEmpty(self):
        self.skipTurnIfnothingSearchable()
        while self.nextUnSearchedPolice():
            for s in self.game.highlightedSpots:
                self.searchEmpty(s)

    def skipTurnIfnothingSearchable(self):
        while self.nextUnSearchedPolice() and not self.getAdjacentSpots():
            self.searchedPolice.append(self.nextUnSearchedPolice()['id'])

        if not self.nextUnSearchedPolice():
            self.done()
            self.setNextState(es.EscapeInTheNightState(self.game))

    def searchEmpty(self, spotId):
        if spotId in self.getAdjacentSpots():
            self.game.searchSpot(spotId)
            self.seen.append(spotId)

        self.skipTurnIfnothingSearchable()

        if self.nextUnSearchedPolice():
            self.game.turn = self.nextUnSearchedPolice()["id"]

        else:
            self.done()
            self.setNextState(es.EscapeInTheNightState(self.game))

        self.game.highlightedSpots = self.getAdjacentSpots()
        self.game.highlightedEdges = self.getAdjacentEdges()

    def searchClue(self, spotId):
        if spotId in self.getAdjacentSpots():
            self.game.searchSpot(spotId, hasClue=True)
            self.seen.append(spotId)
            # end current police turn when search clue
            self.searchedPolice.append(self.nextUnSearchedPolice()['id'])

        if self.nextUnSearchedPolice():
            self.game.turn = self.nextUnSearchedPolice()["id"]

        else:
            self.done()
            self.setNextState(es.EscapeInTheNightState(self.game))

        self.skipTurnIfnothingSearchable()

        self.game.highlightedSpots = self.getAdjacentSpots()
        self.game.highlightedEdges = self.getAdjacentEdges()

    def getAdjacentSpots(self,onlyFromNavTree=False):
        if not self.nextUnSearchedPolice():
            return []
        adj = gt.getAdjacentSpotsFromCrossing(
            self.game.g, self.nextUnSearchedPolice()["node"])

        if onlyFromNavTree:
            adj = list(filter(lambda x: x not in self.game.kills and x not in self.game.clues
                          and x not in self.seen and x in self.game.navGraph, adj))
        else:
            adj = list(filter(lambda x: x not in self.game.kills and x not in self.game.clues
                          and x not in self.seen, adj))
        return adj

    def getAdjacentEdges(self):
        return [(self.nextUnSearchedPolice()["node"], x)for x in self.getAdjacentSpots()]

    def nextUnSearchedPolice(self):
        if len(self.searchedPolice) >= len(self.game.getPoliceList()):
            return None
        else:
            return self.game.getPoliceList()[len(self.searchedPolice)]
