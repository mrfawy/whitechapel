"""The agreement probe (train/diagnostics/agreement_probe.py): how often a network's likeliest move is a reference's."""

from packages.train.tests.league.helpers import saveCheckpoint
from whitechapel.toy.toy import CHASERS, CONNECT_FOUR, GAME, GAME_OPTION, PLAYERS, RUNNERS
from whitechapel.train.diagnostics import agreement_probe
from whitechapel.train.diagnostics.agreement_job import AgreementJob
from whitechapel.train.diagnostics.agreement_probe import AgreementProbe
from whitechapel.train.diagnostics.probe_games import ProbeGames


def test_a_network_agrees_with_itself_every_time(tmp_path):
    network = str(saveCheckpoint(tmp_path / "chaser.pt", CHASERS))
    games = ProbeGames(CHASERS, network, ("greedy", "random"), (0.5, 0.5), 4, 3)
    result = AgreementProbe(GAME, AgreementJob(games, network)).run(workers=1)
    assert set(result.kinds) == {"move"}
    assert result.kinds["move"].games > 0 and result.kinds["move"].rate == 1.0


def test_a_network_agrees_with_a_bot_in_some_share_of_its_decisions(tmp_path):
    network = str(saveCheckpoint(tmp_path / "runner.pt", RUNNERS))
    result = AgreementProbe(GAME, AgreementJob(ProbeGames(RUNNERS, network, ("random",), (1.0,), 6, 1), "greedy")).run(
        1
    )
    record = result.kinds["move"]
    assert record.games > 0 and 0.0 <= record.rate <= 1.0
    assert record.estimate().margin > 0 or record.rate in {0.0, 1.0}


def test_a_symmetric_populations_agreement_is_counted_from_both_seats(tmp_path):
    network = str(saveCheckpoint(tmp_path / "player.pt", PLAYERS, game=CONNECT_FOUR))
    result = AgreementProbe(
        CONNECT_FOUR, AgreementJob(ProbeGames(PLAYERS, network, ("random",), (1.0,), 4, 0), network)
    ).run(1)
    assert set(result.kinds) == {"drop"} and result.kinds["drop"].rate == 1.0


def test_the_agreement_probe_command_prints_its_report(tmp_path, capsys):
    network = str(saveCheckpoint(tmp_path / "chaser.pt", CHASERS))
    agreement_probe.main(
        [*GAME_OPTION, "--population", CHASERS.name, "--network", network, "--reference", "greedy"]
        + ["--opponents", "greedy", "--games", "3"]
    )
    report = capsys.readouterr().out
    assert "greedy" in report and "move" in report and "agreed" in report
