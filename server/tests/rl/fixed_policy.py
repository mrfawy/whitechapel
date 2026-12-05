from rl.policies import Policy


class FixedPolicy(Policy):
    """A policy that always plays one action and counts its episodes."""

    def __init__(self, side, action, reads: frozenset[str] = frozenset()):
        super().__init__(side)
        self.action = action
        self.reads = reads
        self.episodes = 0

    def startEpisode(self, rng):
        self.episodes += 1

    def act(self, env, rng):
        return self.action
