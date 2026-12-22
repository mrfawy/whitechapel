"""The reward breakdown (train/diagnostics/reward_breakdown.py): what each reward term paid a game."""

import pytest

from whitechapel.core.observation_keys import SHAPING
from whitechapel.core.reward_settings import RewardSettings
from whitechapel.core.testing.bounded import steps
from whitechapel.core.testing.count_game import CountGame
from whitechapel.core.testing.count_side import CountSide
from whitechapel.toy.toy import CONNECT_FOUR, GAME_OPTION, PLAYERS, RUNNERS
from whitechapel.toy.toy_env import RUNNER_DISTANCE, ToyEnv
from whitechapel.toy.toy_game import ToyGame
from whitechapel.toy.toy_rewards import ToyRewards
from whitechapel.train.diagnostics import reward_breakdown
from whitechapel.train.diagnostics.game_result import GameResult
from whitechapel.train.diagnostics.game_rewards import EVENTS, OUTCOME
from whitechapel.train.diagnostics.probe_games import ProbeGames
from whitechapel.train.diagnostics.reward_breakdown import RewardBreakdown
from whitechapel.train.diagnostics.reward_ledger import RewardLedger

SHAPED = ToyRewards(runnerDistance=0.5)


class ShapedToyGame(ToyGame):
    """The toy chase with the runner's shaping on."""

    def defaultRewards(self) -> ToyRewards:
        return SHAPED

    def env(self, episode: str, reads: frozenset[str], rewards: RewardSettings | None = None) -> ToyEnv:
        return super().env(episode, reads, rewards or SHAPED)


def ledgerOfCount(seat: CountSide) -> RewardLedger:
    """The count game played to its end, a seat's rewards kept by term."""
    env, ledger = CountGame(), RewardLedger(seat)
    env.reset(seed=0)
    for _ in steps(CountGame.END + 1):
        if all(env.terminations.values()):
            break
        if env.agent_selection == seat:
            ledger.decide(env)
        env.step(0)
        ledger.stepped(env)
    return ledger


def test_each_term_is_paid_as_the_env_pays_it_stretches_included():
    # the first side's shaping restarts where the count reaches half: -phi at its decisions at 0 and 2 (0.0, 0.2)
    first = ledgerOfCount(CountSide.first).rewards()
    assert first.result == GameResult.won
    assert first.terms == pytest.approx({OUTCOME: 1.0, EVENTS: 0.5, SHAPING: -0.2})
    assert first.paid == pytest.approx(1.3) and first.gap == pytest.approx(0.0)
    second = ledgerOfCount(CountSide.second).rewards()
    assert second.result == GameResult.lost and second.terms == pytest.approx({OUTCOME: -1.0, EVENTS: -0.5, SHAPING: 0})


def test_a_games_terms_add_up_to_its_total_reward():
    games = ProbeGames(RUNNERS, "greedy", ("greedy", "random"), (0.5, 0.5), 8, 2)
    result = RewardBreakdown(ShapedToyGame(), games).run(workers=1)
    assert result.terms == [OUTCOME, EVENTS, RUNNER_DISTANCE]
    for game in result.games:
        assert sum(game.terms.values()) == pytest.approx(game.paid)
        assert game.gap == pytest.approx(0.0, abs=1e-9)
    assert any(game.terms[RUNNER_DISTANCE] != 0 for game in result.games)


def test_the_outcome_groups_hold_every_game():
    result = RewardBreakdown(CONNECT_FOUR, ProbeGames(PLAYERS, "random", ("random",), (1.0,), 10, 0)).run(workers=1)
    groups = {r: [g for g in result.games if g.result == r] for r in GameResult}
    assert sum(len(group) for group in groups.values()) == 10
    for won in groups[GameResult.won]:
        assert won.terms[OUTCOME] == 1.0
    means = result.means(GameResult.lost)
    assert means is None or means[OUTCOME] == -1.0


@pytest.mark.slow
def test_the_breakdown_is_the_same_in_worker_processes():
    games = ProbeGames(RUNNERS, "greedy", ("random",), (1.0,), 4, 9)
    assert RewardBreakdown(ShapedToyGame(), games).run(workers=2) == RewardBreakdown(ShapedToyGame(), games).run(1)


def test_the_reward_breakdown_command_prints_its_report(capsys):
    reward_breakdown.main([*GAME_OPTION, "--population", RUNNERS.name, "--network", "greedy", "--opponents", "random"])
    report = capsys.readouterr().out
    assert "add up" in report and all(result.value in report for result in GameResult)
