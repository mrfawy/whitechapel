from enum import Enum


class Seat(str, Enum):
    """Who plays a side in a session (doc/rl-review.md R12).

    policy: a bot or a network, inside the tool.
    human: the person at the tool, with suggestions from a policy if one is set.
    mirrored: someone outside the tool (at a physical board); the person at the
      tool enters what they do, as far as it's public. A mirrored Jack's position
      stays unknown to the engine.
    """

    policy = "policy"
    human = "human"
    mirrored = "mirrored"
