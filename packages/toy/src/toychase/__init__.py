"""Toy games for the tests of the trainer (train/) and the networks
(agents/): small and fast, so that their tests need no Whitechapel. The
chase implements core.game.Game in full, registered as "toy" for --game.
Only the tests use them: a development member of the workspace, which no
other package depends on.

A chase on an 8-node graph (a ring with two chords): the runner, who moves
first, wins by reaching its home; the chaser wins by landing on the runner, or
when the runner runs out of rounds. The chaser doesn't know where home is (its
critic does: its representation reads the env), and it observes the runner's trail, an
optional part of the env that one of its bots also reads.

    toy_side.py        ToySide: runner, chaser
    toy_board.py       the graph, the homes, the rounds of each episode
    runner_view.py, chaser_view.py   RunnerView, ChaserView: what each side knows
    toy_cells.py       the observation both sides' representations share
    runner_representation.py, chaser_representation.py, chaser_critic.py
                       the game's own representations (its "default")
    runner_moves_representation.py  the runner's "moves": a choice per move, flat, numbered unlike the game
    representations.py registers them (the toy's representation entry points)
    toy_graph.py       the observation as a graph (GraphSpec), and the chaser critic's
    toy_rewards.py     ToyRewards: the outcome, each side's shaper by name, the discounts
    toy_env.py         ToyEnv: the PettingZoo AEC environment
    toy_game.py        ToyGame: the game as the trainer sees it
    random_bot.py, greedy_bot.py, tracker_bot.py   the bots; cheater_bot.py, a stand-in benchmark
    bots.py            registers them (the toy's "thoth.policies" entry point)
    chaser_oracle.py   the chaser's oracle, for the tests (the runner has none)
    oracles.py         registers the toy games' oracles (the "thoth.oracles" entry point)
    fixed_policy.py    FixedPolicy: one action always (for tests)
    toy.py             GAME and GAME_OPTION, as the tests use them, and TICTACTOE

And a second game, the toy tic-tac-toe, registered as "tictactoe": symmetric
(its seats are alike: one player plays both) and with draws, for the
framework's tests of those:

    tictactoe_side.py  TicTacToeSide: cross, nought
    tictactoe_env.py   TicTacToeEnv: the PettingZoo AEC environment
    tictactoe_view.py, tictactoe_representation.py   what a seat knows, and its own representation
    tictactoe_game.py  TicTacToeGame: the game as the trainer sees it
    any_cell_bot.py    its random bot
    minimax_oracle.py  its oracle: perfect play, both seats
    turns.py           observeTurn: an observation at a side's turn
"""
