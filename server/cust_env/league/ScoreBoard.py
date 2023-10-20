import os

import json


class ScoreBoard:
    def __init__(self):
        super(ScoreBoard, self).__init__()
        scorePath = "./bank/score/"
        os.makedirs(scorePath, exist_ok=True)
        self.boardPath = f"{scorePath}/score.json"
        self.board = {}
        self.refresh()

    def refresh(self):
        with open(self.boardPath, "r") as read_file:
            self.board = json.load(read_file)

    def removeScore(self, id: str):
        self.refresh()
        del self.board[str(id)]
        with open(self.boardPath, "w") as write_file:
            json.dump(self.board, write_file)

    def getScore(self, id: str):
        self.refresh()
        return self.board[str(id)]

    def storeScore(self, id: str, score: int):
        self.refresh()
        self.board[str(id)] = score
        with open(self.boardPath, "w") as write_file:
            json.dump(self.board, write_file)
