"""The pygame client's command line (ui/client/__main__.py)."""

from pathlib import Path

import pytest

from whitechapel.ui.client.__main__ import parseArgs
from whitechapel.ui.client.client_mode import ClientMode
from whitechapel.ui.client.game_choice import GameChoice


def test_the_repos_play_config_is_a_game_to_watch_and_a_typed_flag_wins():
    file = str(Path(__file__).resolve().parents[1] / "config" / "play.toml")  # the package's own
    args = parseArgs(["--config", file])
    assert (args.mode, args.greedy, args.single_night) == ("watch", False, False)
    args = parseArgs(["--config", file, "--mode", "police", "--single-night"])
    assert (args.mode, args.single_night) == ("police", True)


def test_watching_needs_a_policy_for_each_side_and_assisting_needs_none():
    with pytest.raises(ValueError, match="a policy for each side"):
        GameChoice(ClientMode.watch, jack="shortest_path").newSession()
    assisted = GameChoice(ClientMode.police, jack="shortest_path").newSession()  # the mirrored Jack takes none
    assert not assisted.seating.jackKnown and not assisted.policies
    watched = GameChoice(ClientMode.watch, "shortest_path", "heuristic", seed=3, singleNight=True)
    assert watched.title == "watch: shortest_path vs heuristic" and watched.newSession().seating.watching
