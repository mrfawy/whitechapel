"""A network selection's candidates: every combination of the shape values its config lists."""

from itertools import product

from whitechapel.agents.networks import NetworkKind, NetworkSpec
from whitechapel.core.side import Side
from whitechapel.train.network_select.candidate import Candidate


def candidateGrid(
    side: Side,
    kinds: list[str],
    layers: list[int | None],
    hidden: list[int | None],
    headWidths: list[int | None],
    headLayers: list[int | None],
) -> tuple[Candidate, ...]:
    """One candidate per combination, numbered in that order from 1 (None: the
    network's default). A combination that names no new network (head layers
    with no head width) is an error, not a duplicate."""
    networks = [
        NetworkSpec(NetworkKind(kind), width, depth, headWidth, headDepth)
        for kind, depth, width, headWidth, headDepth in product(kinds, layers, hidden, headWidths, headLayers)
    ]
    names = [network.name for network in networks]
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise ValueError(f"{side.value}: these shapes come up more than once: {', '.join(repeated)}")
    return tuple(Candidate(f"{side.value}-{i}", side, network) for i, network in enumerate(networks, start=1))
