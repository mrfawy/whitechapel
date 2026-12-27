"""Connect Four's bots, registered for either seat by name as this module
imports them: it is what the package names in the "thoth.policies" entry
points (core/policy_registry.py)."""

from connectfour import careful_bot, greedy_bot, random_bot, searcher_bot, tactician_bot

__all__ = ["careful_bot", "greedy_bot", "random_bot", "searcher_bot", "tactician_bot"]
