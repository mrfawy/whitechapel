"""Connect Four for THOTH: PettingZoo's connect_four_v3 as a game of the
framework, registered as "connect_four" for --game. A symmetric game
(core/seats.py): red moves first, yellow second, and either seat sees the
board alike, so one player plays both; a full board without four in a row is
a draw. The rules, the observation, the action mask and the outcome are
PettingZoo's; this package adapts them and adds bots, an oracle and a viewer.

    connect_four_side.py   ConnectFourSide: red, yellow
    connect_four_env.py    ConnectFourEnv: PettingZoo's env as a TurnBasedEnv
    connect_four_view.py   ConnectFourView: what a seat knows, the whole board
    connect_four_representation.py   its own representation, PettingZoo's observation (registered as "default")
    connect_four_game.py   ConnectFourGame: the game as the trainer sees it
    random_bot.py          random: any column
    greedy_bot.py          greedy: wins at once if it can, else blocks the other's win, else any column
    bots.py                registers them (the package's "thoth.policies" entry point)
    solver_oracle.py       solver: the oracle, perfect play (BitBully's solver), which only measures
    oracles.py             registers it (the package's "thoth.oracles" entry point)
    viewer.py              watch two players, replay a traced game, play a seat yourself
"""
