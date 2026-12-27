"""The blunders probe (connectfour/probes/blunders.py), over traced games of the bots."""

from connectfour.connect_four_game import ConnectFourGame
from connectfour.probes.blunders import Blunders
from thoth.core.play_episode import playEpisode
from thoth.core.policy_registry import POLICIES
from thoth.telemetry.recorder import Recorder
from thoth.telemetry.testing.bot_context import BotContext

GAME = ConnectFourGame()


def traced(red: str, yellow: str, games: int = 30):
    players = {"red": red, "yellow": yellow}
    recorder = Recorder(GAME.env("game", frozenset()), GAME, "game", lambda: players)
    policies = {seat: POLICIES.make(seat, players[seat.value]) for seat in GAME.sides}
    for seed in range(games):
        playEpisode(recorder, policies, seed)
    return recorder.trace


def measured(red: str, yellow: str, games: int = 30):
    return Blunders.withSettings([]).measure(BotContext(traced(red, yellow, games), GAME))


def test_careful_never_blunders_one_move_ahead():
    result = measured("careful", "random")
    rates = result.rates("careful")
    assert rates["missed-wins"] == rates["missed-blocks"] == rates["given-wins"] == 0.0
    assert result.players["careful"]["win-chances"] > 0


def test_the_tactician_never_blunders_two_moves_ahead():
    result = measured("tactician", "careful")
    assert set(result.rates("tactician").values()) == {0.0}


def test_careful_misses_forks_and_allows_them():
    rates = measured("careful", "tactician").rates("careful")
    assert rates["missed-forks"] > 0 and rates["allowed-forks"] > 0


def test_random_misses_wins_and_blocks():
    rates = measured("careful", "random").rates("random")
    assert rates["missed-wins"] > 0.5 and rates["missed-blocks"] > 0.5


def test_every_decision_is_counted_once_by_its_player():
    trace = traced("random", "careful", games=5)
    result = Blunders.withSettings([]).measure(BotContext(trace, GAME))
    assert sum(counts["decisions"] for counts in result.players.values()) == len(trace.decisions)
