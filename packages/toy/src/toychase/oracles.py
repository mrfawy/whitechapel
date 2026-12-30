"""The toy games' oracles, registered by side as this module imports them: it
is what the toy names in the "thoth.oracles" entry points
(core/oracle_registry.py): the chase's chaser (its runner has none) and
tic-tac-toe's, for both seats."""

from toychase import chaser_oracle, minimax_oracle

__all__ = ["chaser_oracle", "minimax_oracle"]
