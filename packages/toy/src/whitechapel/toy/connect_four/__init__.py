"""Connect Four, the symmetric toy game: both seats play by the same rules, so
one population plays either seat (core/population.py), and a game may end in a
draw. For the trainer's tests of symmetric games, as the toy chase is for
asymmetric ones.

    connect_four_seat.py      ConnectFourSeat: red (moves first), yellow
    connect_four_board.py     the grid, dropping a disc, four in a row
    connect_four_rewards.py   ConnectFourRewards: the outcome and the discount
    connect_four_env.py       ConnectFourEnv: the PettingZoo AEC environment
    connect_four_graph.py     the observation as a graph: cells and columns
    connect_four_game.py      ConnectFourGame: the game as the trainer sees it ("connect_four")
    random_drop_bot.py, greedy_drop_bot.py   the bots; bots.py registers them
"""
