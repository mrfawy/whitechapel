# whitechapel-env

Letters from Whitechapel as code: the rules engine (a state machine that follows the rulebook), the board, the police's belief tracker, and the game as a turn-based PettingZoo (AEC) environment for reinforcement learning. It needs no torch.

```python
from whitechapel.env.rl.env import WhitechapelEnv
from whitechapel.env.rl.episode import Episode

env = WhitechapelEnv(Episode.night)  # one night per episode; the whole game by default
env.reset(seed=3)
side = env.agent_selection  # Side.jack or Side.police
observation = env.observe(side)  # {"observation": node tables and globals, "action_mask": ...}
```

The two agents are Jack and the police (one agent for the five officers, in turn). Illegal actions raise. The options (rewards and shaping, the belief tracker) are in the module's docstring; the design is in the repository's `doc/rl-review.md`.

The scripted policies are in `whitechapel.env.rl.policies`. For the trainer (`whitechapel-train`), the package names the game (`WhitechapelGame`, registered as `whitechapel`) in the `whitechapel.games` entry points and its scripted policies in `whitechapel.policies`.
