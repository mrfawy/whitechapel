from enum import Enum


class InputStage(str, Enum):
    """What the person at the client is doing now (Controller.stage): the
    buttons, the prompt and the board's marks each follow it."""

    over = "over"  # the game is over
    setup = "setup"  # a night's setup is being clicked in
    watching = "watching"  # two policies play
    awaitingResult = "awaitingResult"  # a search or arrest entered, its result asked
    boardCheck = "boardCheck"  # the suggested search or arrest, answered with one key
    choosing = "choosing"  # a clicked target with several commands: which one
    turn = "turn"  # click a target, or press a command's button
