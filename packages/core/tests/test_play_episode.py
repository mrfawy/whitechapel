"""One episode between two policies (core/play_episode.py), on the toy game."""

from whitechapel.core.play_episode import playEpisode
from whitechapel.toy.toy import GAME
from whitechapel.toy.toy_env import TRAIL
from whitechapel.toy.toy_side import ToySide


def test_an_episode_is_played_to_its_end_and_replays_from_its_seed():
    def played(seed: int):
        env = GAME.env("full", frozenset({TRAIL}))
        players = {
            side: GAME.bot(side, name) for side, name in ((ToySide.runner, "random"), (ToySide.chaser, "tracker"))
        }
        episode = playEpisode(env, players, seed)
        assert all(env.terminations.values())
        return episode

    first = played(3)
    assert first.actions and {side for side, _ in first.actions} == {ToySide.runner, ToySide.chaser}
    assert played(3) == first
    assert set(first.rewards) == {ToySide.runner, ToySide.chaser}


def test_each_decision_is_shown_before_it_is_taken():
    env = GAME.env("short", frozenset())
    seen = []
    episode = playEpisode(env, {s: GAME.bot(s, "random") for s in GAME.sides}, 5, lambda _, side: seen.append(side))
    assert seen == [side for side, _ in episode.actions]
