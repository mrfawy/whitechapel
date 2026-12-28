"""Helpers for the tests that play Whitechapel, in this package and the ones
built on it (play, ui, api).

    testing/
      actors.py        activeActor, actingActor: who acts, as a test expects someone to
      replay.py        the golden games: seeded whole games and a digest of what they observed
      whole_game.py    playWholeGame: one episode played to its end by two policies
      played_game.py   PlayedGame: what such an episode leaves (its actions, rewards and end)
      spots.py         neighbouringSpots, spotDistance: Jack's positions, as tests set them up
"""
