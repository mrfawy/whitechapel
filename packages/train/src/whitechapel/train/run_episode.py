from whitechapel.core.game import Game
from whitechapel.train.train_config import TrainConfig


def checkedEpisode(game: Game, config: TrainConfig, default: str) -> str:
    """The run's episode (`default` when it names none), and its metric, checked to be the game's."""
    episode = config.episode or default
    if episode not in game.episodes or config.metric not in game.metrics:
        raise ValueError(
            f"{game.name} has the episodes {', '.join(game.episodes)} and the metrics {', '.join(game.metrics)}, "
            f"not {episode!r} and {config.metric!r}"
        )
    return episode
