# whitechapel-core

What the game, the trained players and the trainer share, with no game and no torch in it:

- `Game` (`whitechapel.core.game`): a two-sided, turn-based game as the trainer sees it: its sides, scripted policies, PettingZoo AEC environment, episodes, metrics, rewards, warm-up and, for graph networks, its observation as a `GraphSpec`.
- `Side`, `Policy`, `RewardSettings`, `EpisodeEnd`, `WarmUp`, `GraphSpec` (`NodeType`, `GraphHead`): the parts of that protocol.
- `playEpisode`, `loadGame` (a game by `module:Class` or by its name in the `whitechapel.games` entry points), the config-file loader the commands use, and `whitechapel.core.testing` (small test helpers).

Implement `Game` for your own game and `whitechapel-train` trains it; Letters from Whitechapel's implementation is `whitechapel.env.rl.whitechapel_game.WhitechapelGame`.
