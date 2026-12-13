from whitechapel.core.policy_registry import registerPolicy
from whitechapel.toy.greedy_bot import GreedyBot
from whitechapel.toy.toy_side import ToySide


@registerPolicy(ToySide.chaser, "oracle")
class OracleBot(GreedyBot):
    """The greedy chaser under its own name: the toy's stand-in for a benchmark
    (a bot that knows what its side can't, as Whitechapel's cheating police do),
    for the trainer's tests of a league that measures against one."""

    botName = "oracle"
