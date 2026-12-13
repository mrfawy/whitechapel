from whitechapel.toy.greedy_bot import GreedyBot


class OracleBot(GreedyBot):
    """The toy chaser's benchmark (ToyGame.benchmarkBot), never a player: the
    greedy chaser under its own name, standing in for a bot that knows what its
    side can't, as Whitechapel's cheating police do."""

    botName = "oracle"
