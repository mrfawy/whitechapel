from thoth.core.policy_registry import POLICIES
from toychase.greedy_bot import GreedyBot
from toychase.toy_side import ToySide


@POLICIES.register(ToySide.chaser, "cheater")
class CheaterBot(GreedyBot):
    """The greedy chaser under its own name: the toy's stand-in for a benchmark
    (a bot that knows what its side can't, as Whitechapel's cheating police do),
    for the trainer's tests of a league that measures against one."""
