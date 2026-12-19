from dataclasses import dataclass


@dataclass(frozen=True)
class PolicyProbe:
    """How a run's end network plays, on its own games against the run's kind
    of opponents, next to its start network on the same positions:

    - changed: the share of its positions where its likeliest move isn't the
      start network's; klFromStart: the mean divergence of its move
      probabilities from the start network's (KL, in nats). Both near 0: the
      run barely moved the policy.
    - entropy: its mean entropy over the legal moves (how undecided it plays).
    - kinds: its decisions of each kind per game (Game.actionKind).
    - outcome, shaping: the mean outcome reward and shaping per game, the two
      parts of its returns.
    - criticExplained: the share of its decisions' returns its critic explains
      (1: perfectly; 0: no better than their mean); None if its critic can't be
      read.
    - winRate: its share of the probe's games won."""

    games: int
    decisions: int
    changed: float
    klFromStart: float
    entropy: float
    kinds: dict[str, float]
    outcome: float
    shaping: float
    criticExplained: float | None
    winRate: float
