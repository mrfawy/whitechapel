"""The pygame client's command line (ui/client/__main__.py)."""

from agents.paths import SERVER
from ui.client.__main__ import parseArgs


def test_the_repos_play_config_is_a_game_to_watch_and_a_typed_flag_wins():
    file = str(SERVER / "config" / "play.toml")
    args = parseArgs(["--config", file])
    assert (args.mode, args.greedy, args.single_night) == ("watch", False, False)
    args = parseArgs(["--config", file, "--mode", "police", "--single-night"])
    assert (args.mode, args.single_night) == ("police", True)
