NETS = ("mlp", "gnn")


def build(net: str, side, observationSpace, actions: int, hidden: int, layers: int = 0):
    """(actor, critic) of the given kind: "mlp" (flat, B6) or "gnn" (rl/networks/gnn, R3)."""
    if net == "mlp":
        from rl.networks.critic import Critic
        from rl.networks.masked_actor import MaskedActor

        return MaskedActor(observationSpace, actions, hidden), Critic(observationSpace, hidden)
    if net == "gnn":
        from rl.networks.gnn import GraphActor, GraphCritic

        return GraphActor(observationSpace, side, hidden, layers), GraphCritic(observationSpace, hidden, layers)
    raise ValueError(f"unknown network {net!r}; choose from {NETS}")
