"""The toy's bots, registered by side and name as this module imports them: it
is what the toy names in the "whitechapel.policies" entry points
(core/policy_registry.py). FixedPolicy, a test's stand-in, is not one."""

from whitechapel.toy import greedy_bot, oracle_bot, random_bot, tracker_bot

__all__ = ["greedy_bot", "oracle_bot", "random_bot", "tracker_bot"]
