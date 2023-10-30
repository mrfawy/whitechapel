import os

import json

from pathlib import Path


class ScoreBoard:
    def __init__(self):
        super(ScoreBoard, self).__init__()
        scorePath = f"{Path(__file__).parent.resolve()}/bank/score"
        os.makedirs(scorePath, exist_ok=True)
        self.boardPath = f"{scorePath}/score.json"
        self.board = {}

        # if no score file, create empty one
        if not Path(self.boardPath).is_file():
            with open(self.boardPath, "w") as write_file:
                json.dump(self.board, write_file)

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
