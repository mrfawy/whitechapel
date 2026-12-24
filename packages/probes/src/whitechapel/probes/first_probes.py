"""This package's probes, registered as this module imports them: it is what
the package names in the "whitechapel.probes" entry points (telemetry/probe_registry.py)."""

from whitechapel.probes import agreement, critic, kinds, moved, rewards

__all__ = ["agreement", "critic", "kinds", "moved", "rewards"]
