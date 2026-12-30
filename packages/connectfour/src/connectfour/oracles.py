"""Connect Four's oracle, registered for either seat as this module imports
it: it is what the package names in the "thoth.oracles" entry points
(core/oracle_registry.py)."""

from connectfour import solver_oracle

__all__ = ["solver_oracle"]
