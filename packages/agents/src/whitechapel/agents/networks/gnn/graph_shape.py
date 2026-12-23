from dataclasses import dataclass

from whitechapel.core.option import option

SMALL_HEAD_LAYERS = 2  # a head's hidden layers when it has no width to set


@dataclass(frozen=True)
class GraphShape:
    """A graph network's shape (kinds gnn and gat, doc/rl-review.md R3).

    headWidth, headLayers: the heads turn the node embeddings into move scores
    (actor) or a value (critic); with a width, each is `headLayers` hidden layers
    of it, so the network combines what the message-passing layers gathered in
    more complex ways without seeing further across the board. Width 0 is the
    small heads, which have no layers to set.

    auxiliary: the actor also gets a head per auxiliary target its game declares
    (GraphSpec.auxiliary), trained beside PPO on what the side can't see and
    never played (doc/auxiliary-heads.md); a side with no targets has none. The
    critic has none either way."""

    layers: int = option(default=3, helpText="{whose} {role}'s message-passing layers (0: the per-node head)")
    hidden: int = option(default=64, helpText="{whose} {role}'s width")
    headWidth: int = option(
        default=0, helpText="{whose} {role}'s head width: hidden layers of it after the graph layers (0: small)"
    )
    headLayers: int = option(
        default=SMALL_HEAD_LAYERS, helpText="{whose} {role}'s hidden layers in each head with a width"
    )
    auxiliary: bool = option(
        default=False,
        helpText="{whose} {role}'s auxiliary heads, trained on what the side can't see (the actor's only; "
        "a game's sides declare their targets)",
    )

    def __post_init__(self):
        if self.headLayers != SMALL_HEAD_LAYERS and not self.headWidth:
            raise ValueError(f"head layers ({self.headLayers}) need a head width: the small heads have none to set")
        if self.headLayers < 1:
            raise ValueError(f"a head has at least one hidden layer, not {self.headLayers}")
