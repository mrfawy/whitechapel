"""The toy games' bots, registered by side and name as this module imports
them: it is what the toy names in the "thoth.policies" entry points
(core/policy_registry.py): the chase's, and tic-tac-toe's any_cell_bot.
FixedPolicy, a test's stand-in, is not one."""

from toychase import any_cell_bot, greedy_bot, oracle_bot, random_bot, tracker_bot

__all__ = ["any_cell_bot", "greedy_bot", "oracle_bot", "random_bot", "tracker_bot"]
