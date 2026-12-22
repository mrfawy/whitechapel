"""Helpers for the tests of every package (doc/guidelines.md, Dependencies and tests).
They fail a test with an AssertionError, as pytest reports a failed assert, so
core needs no pytest.

    testing/
      bounded.py   steps: a loop in a test that can't hang
      present.py   present: a value a test expects, narrowed from an Optional
      count_game.py  CountGame: the smallest TurnBasedEnv with every kind of reward
"""
