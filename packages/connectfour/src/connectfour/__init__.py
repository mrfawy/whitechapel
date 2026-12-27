"""Connect Four for THOTH: PettingZoo's connect_four_v3 as a game of the
framework, registered as "connect_four" for --game. A symmetric game
(core/seats.py): red moves first, yellow second, and either seat sees the
board alike, so one player plays both; a full board without four in a row is
a draw. The rules, the observation, the action mask and the outcome are
PettingZoo's; this package adapts them and adds bots and a viewer.

    connect_four_side.py   ConnectFourSide: red, yellow
    connect_four_env.py    ConnectFourEnv: PettingZoo's env as a TurnBasedEnv
    connect_four_view.py   ConnectFourView: what a seat knows, the whole board
    connect_four_representation.py   its own representation, PettingZoo's observation (registered as "default")
    column_threats.py      what each column holds one move ahead, from a seat's board
    threats_representation.py   the board and each column's threats (registered as "threats")
    tactics_representation.py   the threats and each column's forks, made and allowed (registered as "tactics")
    endgame_representation.py   the tactics and every empty cell that completes a four (registered as "endgame")
    representations.py     registers them (the package's representation entry points)
    connect_four_game.py   ConnectFourGame: the game as the trainer sees it
    random_bot.py          random: any column
    greedy_bot.py          greedy: wins at once if it can, else blocks the other's win, else any column
    careful_bot.py         careful: wins at once, else blocks, else avoids dropping under the other's win
    board_moves.py         a seat's board after a drop, and from the other seat's side
    column_forks.py        two moves ahead: a drop that forks, a drop that allows the other a fork
    tactician_bot.py       tactician: careful, and two moves ahead: makes forks, allows none
    negamax.py             a few moves of alpha-beta from a seat's board, the horizon scored by threat cells
    searcher_bot.py        searcher: the best drop by negamax, four drops deep
    bots.py                registers them (the package's "thoth.policies" entry point)
    probes/                its own probes: blunders (missed wins and blocks, drops under a win)
    viewer.py              watch two players, replay a traced game, play a seat yourself
"""
