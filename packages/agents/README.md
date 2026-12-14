# whitechapel-agents

The trained players: graph (GNN, GATv2) and flat networks, their checkpoints, and a checkpoint as a policy.

Each kind of network is a `NetworkFamily` registered by name (`@NETWORKS.register("gnn")`, `agents/networks/network_registry.py`): its shape (a dataclass whose fields are the kind's settings and defaults), how a checkpoint keeps that shape, and the actor and critic it builds. A `NetworkSpec` names a kind and holds its shape; a checkpoint records the kind as its `"net"`, so loading one rebuilds the right network before its weights go in. A new kind of network is one registered class, its shape and its modules, in this package or in another that names its module in the `whitechapel.networks` entry points.

`whitechapel.agents.makePolicy(game, side, spec)` gives one of the game's scripted policies by name, or a trained network from a checkpoint (`.pt`). A graph network reads its side's observation as the game's `GraphSpec`, so the same code serves any game that describes one.
