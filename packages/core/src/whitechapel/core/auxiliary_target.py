from dataclasses import dataclass


@dataclass(frozen=True)
class AuxiliaryTarget:
    """A hidden fact of the game a side's network may learn to predict from what
    the side observes, in training only (doc/auxiliary-heads.md): which node of
    `nodeType` the truth is on.

    name: the target's name; it names the head's weights and the target's
      measurements in training, so a game never renames it.
    truth: the field of the observation's privileged part that holds the truth
      (GraphSpec.privileged): one value per node, 1 on the true node; all zeros
      where the truth is unknown, which training leaves out.
    nodeType: the node type it ranges over (a NodeType's name): the first, the
      one the privileged fields are per node of.
    prior: the column of that node type's features that is the game's own guess
      (Whitechapel's police: the belief), which the head corrects; None: no prior."""

    name: str
    truth: str
    nodeType: str
    prior: int | None = None
