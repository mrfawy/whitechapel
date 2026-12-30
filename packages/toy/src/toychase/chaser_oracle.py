from thoth.core.oracle_registry import ORACLES
from toychase.greedy_bot import GreedyBot
from toychase.toy_side import ToySide


@ORACLES.register(ToySide.chaser, "stand-in")
class ChaserOracle(GreedyBot):
    """The greedy chaser as the chase's oracle, for the tests: the chaser's
    seat alone has one, so they see an asymmetric game whose one seat has
    none."""
