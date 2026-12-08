"""A network selection's candidates: every combination of the shape values its config lists."""

from itertools import product

from whitechapel.core.side import Side
from whitechapel.train.network_arguments import FIELDS, specOf
from whitechapel.train.network_select.candidate import Candidate

# the order the combinations are numbered in: kind, then depth, then width, then heads
NUMBERING = ("net", "layers", "hidden", "head_width", "head_layers")


def candidateGrid(side: Side, actor: dict[str, list], critic: dict[str, list]) -> tuple[Candidate, ...]:
    """One candidate per combination of the actor's values and the critic's
    (each by field of network_arguments.FIELDS), numbered in that order from 1:
    the actor's first, by NUMBERING. A critic value of None takes the actor's, so
    a critic that lists nothing has each candidate's actor shape. A combination
    that names no new network (head layers with no head width) is an error, not a
    duplicate."""
    lists = [actor[field] for field in NUMBERING] + [critic[field] for field in NUMBERING]
    count = len(NUMBERING)
    networks = [specOf(_inFields(values[:count]), _inFields(values[count:])) for values in product(*lists)]
    names = [network.name for network in networks]
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise ValueError(f"{side.value}: these shapes come up more than once: {', '.join(repeated)}")
    return tuple(Candidate(f"{side.value}-{i}", side, network) for i, network in enumerate(networks, start=1))


def _inFields(values: tuple) -> list:
    """One network's values, from NUMBERING's order to FIELDS'."""
    byField = dict(zip(NUMBERING, values, strict=True))
    return [byField[field] for field in FIELDS]
