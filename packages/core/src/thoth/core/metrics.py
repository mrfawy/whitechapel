"""The rates training measures its learners by. Every game has WIN, the
learner's win rate; a game may add its own (`Game.metrics`), each the share of
games that met it (`EpisodeEnd.hits`)."""

WIN = "win"


def rateKey(metric: str) -> str:
    """A rate's name in a checkpoint's meta and in TensorBoard (eval/<rateKey>)."""
    return f"{metric}_rate"
