# whitechapel-core

What the game, the trained players and the trainer share, with no game and no torch in it:

- `Game` (`whitechapel.core.game`): a two-sided, turn-based game as the trainer sees it: its sides, scripted policies, PettingZoo AEC environment, episodes, metrics, rewards, warm-up and, for graph networks, its observation as a `GraphSpec`.
- `Side`, `Policy`, `RewardSettings`, `EpisodeEnd`, `WarmUp`, `GraphSpec` (`NodeType`, `GraphHead`): the parts of that protocol.
- `TurnBasedEnv`: the base of a game's PettingZoo environment, which leaves only the rules to the game; `ScriptedPolicy`: the base of its bots.
- Plugins: a package names, in each kind's entry-point group (`whitechapel.games`, `whitechapel.policies`, `whitechapel.networks`), the module whose classes register themselves with that kind's registry: `@GAMES.register` (`core/game_registry.py`), `@POLICIES.register(side, name)` (`core/policy_registry.py`), each a `Registry` (`core/registry.py`); `GAMES.load(name)` makes a game by its name, `POLICIES.make(side, name)` a scripted policy.
- `playEpisode`, the config-file loader the commands use, and `whitechapel.core.testing` (small test helpers).

Implement `Game` for your own game and `whitechapel-train` trains it; Letters from Whitechapel's implementation is `whitechapel.env.rl.whitechapel_game.WhitechapelGame`.
