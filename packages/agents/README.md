# whitechapel-agents

The trained players: the networks, their checkpoints, and a checkpoint as a policy. It knows no game, only `core`'s protocols.

- `networks/`: the kinds of network (`mlp`, `gnn`, `gat`), each a `NetworkFamily` registered by name (`networks/network_registry.py`), with its shape; `networks/gnn/` includes the auxiliary heads.
- `checkpoint.py`: the one reader and writer of `.pt` files (actor, critic, shapes, the run's record).
- `make_policy.py` (`makePolicy(game, side, spec)`): a bot by name, or a checkpoint as a policy (`trained_policy.py`).

How it fits with the other packages: [architecture](../../doc/architecture.md).
