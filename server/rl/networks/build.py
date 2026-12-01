NETS = ("mlp", "gnn", "gat")


def build(net: str, side, observationSpace, actions: int, hidden: int, layers: int = 0):
    """(actor, critic) of the given kind: "mlp" (flat, B6), "gnn" (rl/networks/gnn,
    R3: neighbours averaged) or "gat" (the same with GATv2 attention, R3)."""
    if net == "mlp":
        from rl.networks.critic import Critic
        from rl.networks.masked_actor import MaskedActor

        return MaskedActor(observationSpace, actions, hidden), Critic(observationSpace, hidden)
    if net in ("gnn", "gat"):
        from rl.networks.gnn import GraphActor, GraphCritic

        layer = "mean" if net == "gnn" else "attention"
        return (
            GraphActor(observationSpace, side, hidden, layers, layer),
            GraphCritic(observationSpace, hidden, layers, layer),
        )
    raise ValueError(f"unknown network {net!r}; choose from {NETS}")
