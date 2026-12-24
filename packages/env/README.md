# whitechapel-env

Letters from Whitechapel: the rules engine (a state machine that follows the rulebook), the board, the police's belief tracker, and the game as a PettingZoo (AEC) environment. It needs no torch.

- `engine.py`, `fsm/`, `commands/`, `events/`, `components/`: the engine and the board; `board/`: its data.
- `rl/env.py` (`WhitechapelEnv`), `rl/whitechapel_game.py` (`WhitechapelGame`, registered as `whitechapel`), `rl/graph.py`: the environment, the game as the trainer sees it, each side's graph.
- `rl/policies/`: the bots; `rl/shaping/`: the reward shapers. Both register by side and name, through the entry points in `pyproject.toml`.
- `rl/probes/`: Whitechapel's own probes over traces ([telemetry](../../doc/telemetry.md#probes)), `jack-spot` and `shaper-moves`, registered in telemetry's `PROBES` through the `whitechapel.probes` entry point; the one thing it takes from `telemetry`.

```python
from whitechapel.env.rl.env import WhitechapelEnv
from whitechapel.env.rl.episode import Episode

env = WhitechapelEnv(Episode.night)  # one night per episode; the whole game by default
env.reset(seed=3)
observation = env.observe(env.agent_selection)  # {"observation": ..., "action_mask": ...}
```

How it fits with the other packages: [architecture](../../doc/architecture.md); the learning design: [rl-review](../../doc/rl-review.md).
