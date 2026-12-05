"""Letters from Whitechapel: the game itself and its learning environment. Nothing
here imports torch, the trainer or a client (doc/guidelines.md, The engine).

    env/
      game.py, game_config.py   Game: the engine wired together, and its settings
      components/               the board (graph/) and the trackers (track/)
      events/, commands/        what happens in a game, and what players do
      fsm/                      the rules as a state machine
      rl/                       the PettingZoo environment, its encoding, rewards and scripted policies
      board/                    the board's data: its graph and its alleys
      testing/                  helpers for the tests that play the game
"""
