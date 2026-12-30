"""An agent against its game's oracles (train/oracle/): every seat it plays
against the other seat's oracle, beside perfect play's. The toy games stand
in: tic-tac-toe's seats share a perfect oracle (two of them always draw), and
the chase's chaser alone has one."""

import pytest

from thoth.core.testing.present import present
from thoth.train import paths
from thoth.train.oracle.__main__ import main
from thoth.train.oracle.oracle_measure import measureSeats
from thoth.train.oracle.oracle_settings import OracleSettings
from thoth.train.oracle.seat_measurement import SeatMeasurement
from toychase.tictactoe_side import TicTacToeSide
from toychase.toy import GAME, TICTACTOE
from toychase.toy_side import ToySide

GAMES = 10


def test_a_symmetric_games_player_is_measured_in_both_seats_beside_perfect_play_which_draws():
    seats = measureSeats(TICTACTOE, "random", TicTacToeSide.cross, OracleSettings(games=GAMES))
    assert [seat.seat for seat in seats] == [TicTacToeSide.cross, TicTacToeSide.nought]
    for seat in seats:
        agent, ceiling = present(seat.agent), present(seat.ceiling)
        assert agent.games == GAMES and agent.winsOf(seat.seat) == 0  # no one beats perfect play
        assert ceiling.games == ceiling.draws == GAMES
        assert "; perfect play: 50% [" in seat.line() and seat.line().endswith(f"(0 won, {GAMES} drawn, 0 lost)")


def test_a_seat_whose_own_side_has_no_oracle_is_measured_without_a_ceiling():
    (seat,) = measureSeats(GAME, "greedy", ToySide.runner, OracleSettings(games=GAMES))
    assert seat.oracle == "stand-in" and present(seat.agent).games == GAMES and seat.ceiling is None
    assert seat.line().startswith("as runner vs chaser's oracle (stand-in): ")
    assert seat.line().endswith("; perfect play: no ceiling, it has no oracle")


def test_a_player_with_no_oracle_against_it_has_nothing_to_measure():
    with pytest.raises(ValueError, match="toy has no runner oracle: nothing to measure chaser against"):
        measureSeats(GAME, "greedy", ToySide.chaser, OracleSettings(games=GAMES))


def test_a_seat_whose_rival_has_no_oracle_says_it_is_not_measured():
    assert SeatMeasurement(ToySide.chaser, None, None, None).line() == "as chaser: not measured, runner has no oracle"


def test_a_measurement_is_printed_and_appended_to_the_games_measurements(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(paths, "ORACLE_RECORDS", tmp_path / "oracles")
    for _ in range(2):
        main(["--game", "tictactoe", "random", "--games", str(GAMES)])
    printed = capsys.readouterr().out
    kept = (tmp_path / "oracles" / "tictactoe" / "measurements.txt").read_text()
    assert kept.count(f"random as cross, {GAMES} games a seat") == 2
    assert "  as cross vs nought's oracle (minimax): " in kept and "  as nought vs cross's oracle (minimax): " in kept
    assert printed.splitlines()[1] in kept


def test_a_game_without_oracles_is_refused_by_the_command(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "ORACLE_RECORDS", tmp_path / "oracles")
    with pytest.raises(SystemExit, match="toy has no runner oracle"):
        main(["--game", "toy", "greedy", "--side", "chaser", "--games", str(GAMES)])
    assert not (tmp_path / "oracles").exists()
