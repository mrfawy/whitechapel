"""A network selection's candidates: every combination of the shape values its config lists."""

from dataclasses import fields
from itertools import product

from whitechapel.core.side import Side
from whitechapel.train.network_options import networkOptions, networkSpec
from whitechapel.train.network_select.candidate import Candidate

LEFT_OUT = [None]  # an option not listed: its default (an actor's) or the actor's value (a critic's)


def candidateGrid(side: Side, actor: dict[str, list], critic: dict[str, list]) -> tuple[Candidate, ...]:
    """One candidate per combination of the actor's values and the critic's
    (by network option, network_options.py), numbered in that order from 1: the
    actor's first, in the options' order (the kind, then a graph network's depth,
    width and heads). A critic value of None takes the actor's, so a critic
    that lists nothing has each candidate's actor shape; an option not listed at
    all is left out (the auxiliary heads, which only a few runs turn on). A combination that
    names no new network (head layers with no head width) is an error, not a
    duplicate."""
    numbering = [f.name for f in fields(networkOptions())]
    count = len(numbering)
    lists = [actor.get(name, LEFT_OUT) for name in numbering] + [critic.get(name, LEFT_OUT) for name in numbering]
    networks = [
        networkSpec(
            dict(zip(numbering, values[:count], strict=True)), dict(zip(numbering, values[count:], strict=True))
        )
        for values in product(*lists)
    ]
    names = [network.name for network in networks]
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise ValueError(f"{side.value}: these shapes come up more than once: {', '.join(repeated)}")
    return tuple(Candidate(f"{side.value}-{i}", side, network) for i, network in enumerate(networks, start=1))
