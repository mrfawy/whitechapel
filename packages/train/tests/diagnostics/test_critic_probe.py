"""The critic probe (train/diagnostics/critic_probe.py): can a position predict how the game goes?"""

import pytest

from packages.train.tests.league.helpers import saveCheckpoint
from whitechapel.toy.toy import CHASERS, CONNECT_FOUR, CONNECT_FOUR_OPTION, GAME, GAME_OPTION, PLAYERS, RUNNERS
from whitechapel.train.diagnostics import critic_probe
from whitechapel.train.diagnostics.critic_job import CriticJob
from whitechapel.train.diagnostics.critic_probe import CriticProbe
from whitechapel.train.diagnostics.critic_recorder import recordCriticGame, stretchReturns
from whitechapel.train.diagnostics.probe_games import ProbeGames
from whitechapel.train.diagnostics.return_target import ReturnTarget


def test_a_stretchs_return_stops_where_the_stretch_ends():
    assert stretchReturns([1.0, 1.0, 1.0, 1.0], {1}, 1.0) == [2.0, 1.0, 2.0, 1.0]
    assert stretchReturns([0.0, 1.0], set(), 0.5) == [0.5, 1.0]


def test_a_games_returns_end_in_its_outcome_and_without_stretches_run_to_its_end(tmp_path):
    network = str(saveCheckpoint(tmp_path / "runner.pt", RUNNERS))  # the runner moves first: it always decides
    seating = ProbeGames(RUNNERS, network, ("greedy",), (1.0,), 1, 5).seatings()[0]
    game = recordCriticGame(GAME, network, seating)
    returns = game.returns
    assert game.decisions > 0 and len(game.values) == game.decisions  # the network's own critic judged each one
    outcome = returns[ReturnTarget.outcome][0]
    assert outcome in {1.0, -1.0} and set(returns[ReturnTarget.outcome]) == {outcome}
    assert returns[ReturnTarget.everything][-1] == pytest.approx(outcome)  # the toy pays the outcome alone
    assert returns[ReturnTarget.stretch] == pytest.approx(returns[ReturnTarget.everything])  # one stretch: the game


def test_the_critic_probe_explains_at_most_all_of_the_held_out_returns(tmp_path):
    network = str(saveCheckpoint(tmp_path / "runner.pt", RUNNERS))
    games = ProbeGames(RUNNERS, network, ("greedy", "random"), (0.5, 0.5), 10, 7)
    result = CriticProbe(GAME, CriticJob(games, 2)).run(workers=1)
    assert result.games == 10 and result.heldOutGames == 2
    assert result.trainingDecisions > 0 and result.heldOutDecisions > 0
    shares = [s for s in [*result.fresh.values(), *result.own.values()] if s is not None]
    assert shares and all(share <= 1.0 for share in shares)
    assert result.own[ReturnTarget.everything] is not None  # its own critic was read


def test_the_critic_probe_is_the_same_for_the_same_seed(tmp_path):
    network = str(saveCheckpoint(tmp_path / "runner.pt", RUNNERS))
    job = CriticJob(ProbeGames(RUNNERS, network, ("random",), (1.0,), 5, 2), 1)
    assert CriticProbe(GAME, job).run(workers=1) == CriticProbe(GAME, job).run(workers=1)


def test_a_symmetric_populations_critic_is_probed_from_both_seats(tmp_path):
    network = str(saveCheckpoint(tmp_path / "player.pt", PLAYERS, game=CONNECT_FOUR))
    result = CriticProbe(CONNECT_FOUR, CriticJob(ProbeGames(PLAYERS, network, ("random",), (1.0,), 6, 1), 1)).run(1)
    assert result.population == PLAYERS.name and result.trainingDecisions > 0


def test_the_critic_probe_probes_networks_not_bots():
    with pytest.raises(ValueError, match="a network"):
        CriticProbe(GAME, CriticJob(ProbeGames(RUNNERS, "greedy", ("random",), (1.0,), 5, 0), 1))


def test_the_critic_probe_command_prints_its_report(tmp_path, capsys):
    network = str(saveCheckpoint(tmp_path / "chaser.pt", CHASERS))
    critic_probe.main(
        [*GAME_OPTION, "--population", CHASERS.name, "--network", network, "--opponents", "greedy", "random"]
        + ["--weights", "1", "3", "--games", "5", "--epochs", "1", "--seed", "4"]
    )
    report = capsys.readouterr().out
    assert CHASERS.name in report and all(target.value in report for target in ReturnTarget)


def test_the_critic_probe_command_names_a_population_the_game_doesnt_have(tmp_path):
    network = str(saveCheckpoint(tmp_path / "player.pt", PLAYERS, game=CONNECT_FOUR))
    with pytest.raises(SystemExit, match="no population"):
        critic_probe.main(
            [*CONNECT_FOUR_OPTION, "--population", "player.red", "--network", network, "--opponents", "random"]
        )
