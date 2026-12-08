# whitechapel-agents

The trained players: graph (GNN, GATv2) and flat networks, their checkpoints, and a checkpoint as a policy.

`whitechapel.agents.makePolicy(game, side, spec)` gives one of the game's scripted policies by name, or a trained network from a checkpoint (`.pt`). A graph network reads its side's observation as the game's `GraphSpec`, so the same code serves any game that describes one.
