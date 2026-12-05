"""One episode between two policies (core/play_episode.py)."""

from core.play_episode import playEpisode
from rl.reads import BELIEF
from rl.side import Side
from rl.whitechapel_game import WhitechapelGame

GAME = WhitechapelGame()


def test_an_episode_is_played_to_its_end_and_replays_from_its_seed():
    def played(seed: int):
        env = GAME.env("night", frozenset({BELIEF}))
        players = {side: GAME.bot(side, name) for side, name in ((Side.jack, "evasive"), (Side.police, "heuristic"))}
        episode = playEpisode(env, players, seed)
        assert all(env.terminations.values())
        return episode

    first = played(3)
    assert first.actions and {side for side, _ in first.actions} == {Side.jack, Side.police}
    assert played(3) == first
    assert set(first.rewards) == {Side.jack, Side.police}


def test_each_decision_is_shown_before_it_is_taken():
    env = GAME.env("night", frozenset())
    seen = []
    episode = playEpisode(env, {s: GAME.bot(s, "random") for s in GAME.sides}, 5, lambda _, side: seen.append(side))
    assert seen == [side for side, _ in episode.actions]
