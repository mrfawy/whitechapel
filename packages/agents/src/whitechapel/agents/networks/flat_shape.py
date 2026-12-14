from dataclasses import dataclass

from whitechapel.core.option import option


@dataclass(frozen=True)
class FlatShape:
    """The flat network's shape (kind mlp, doc/rl-review.md B6): the observation
    as one vector through an MLP of this width."""

    hidden: int = option(default=256, helpText="{whose} {role}'s width")
