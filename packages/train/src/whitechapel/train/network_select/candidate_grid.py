"""A network selection's candidates: every combination of the shape values its config lists."""

from dataclasses import fields
from itertools import product

from whitechapel.core.population import Population
from whitechapel.train.network_options import networkOptions, networkSpec
from whitechapel.train.network_select.candidate import Candidate


def candidateGrid(population: Population, actor: dict[str, list], critic: dict[str, list]) -> tuple[Candidate, ...]:
    """The population's candidates: one per combination of the actor's values and the critic's
    (by network option, network_options.py), numbered in that order from 1: the
    actor's first, in the options' order (the kind, then a graph network's depth,
    width and heads). A critic value of None takes the actor's, so a critic
    that lists nothing has each candidate's actor shape. A combination that
    names no new network (head layers with no head width) is an error, not a
    duplicate."""
    numbering = [f.name for f in fields(networkOptions())]
    count = len(numbering)
    lists = [actor[name] for name in numbering] + [critic[name] for name in numbering]
    networks = [
        networkSpec(
            dict(zip(numbering, values[:count], strict=True)), dict(zip(numbering, values[count:], strict=True))
        )
        for values in product(*lists)
    ]
    names = [network.name for network in networks]
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise ValueError(f"{population.name}: these shapes come up more than once: {', '.join(repeated)}")
    return tuple(
        Candidate(f"{population.name}-{i}", population.name, network) for i, network in enumerate(networks, start=1)
    )
