"""Connect Four's bots, registered by seat and name as this module imports them:
what the toy names in its "whitechapel.policies" entry points
(core/policy_registry.py). Each registers for both seats."""

from whitechapel.toy.connect_four import greedy_drop_bot, random_drop_bot

__all__ = ["greedy_drop_bot", "random_drop_bot"]
