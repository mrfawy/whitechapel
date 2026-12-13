"""A toy game for the tests of the trainer (train/) and the networks
(agents/): small and fast, so that their tests need no Whitechapel. It
implements core.game.Game in full, and registers it as "toy" for --game.
Only the tests use it: a development member of the workspace, which no
other package depends on.

A chase on an 8-node graph (a ring with two chords): the runner, who moves
first, wins by reaching its home; the chaser wins by landing on the runner, or
when the runner runs out of rounds. The chaser doesn't know where home is (its
critic does, as the privileged part), and it observes the runner's trail, an
optional part of the env that one of its bots also reads.

    toy_side.py        ToySide: runner, chaser
    toy_board.py       the graph, the homes, the rounds of each episode
    toy_graph.py       each side's GraphSpec
    toy_rewards.py     ToyRewards: the outcome, the runner's shaping, the discounts
    toy_env.py         ToyEnv: the PettingZoo AEC environment
    toy_game.py        ToyGame: the game as the trainer sees it
    toy_bot.py         ToyBot: the scripted policies' base
    random_bot.py, greedy_bot.py, tracker_bot.py   the bots; oracle_bot.py, a stand-in benchmark
    fixed_policy.py    FixedPolicy: one action always (for tests)
    toy.py             GAME and GAME_OPTION, as the tests use them
    turns.py           observeTurn: an observation at a side's turn
"""

# importing the toy registers its bots by name (core/policy_registry.py)
from whitechapel.toy import greedy_bot, oracle_bot, random_bot, tracker_bot

__all__ = ["greedy_bot", "oracle_bot", "random_bot", "tracker_bot"]
