"""A job's stop flag (train/stop_flag.py): a PPO run raised one stops at its
next evaluation, a league after the generation under way, each done with
what it produced."""

from packages.train.tests.league.fakes import FakeTrainer
from packages.train.tests.league.helpers import newLeague
from thoth.agents.networks import NetworkSpec
from thoth.train import train
from thoth.train.league.models import Role
from thoth.train.ppo_config import PPOConfig
from thoth.train.ppo_schedule import PPOSchedule
from thoth.train.stop_flag import StopFlag
from thoth.train.train_config import TrainConfig
from thoth.train.train_request import TrainRequest
from toychase.toy import GAME
from toychase.toy_side import ToySide


def test_a_flag_is_raised_and_lowered_in_its_jobs_folder(tmp_path):
    flag = StopFlag(tmp_path / "job")
    assert not flag.raised
    flag.raiseFlag()
    assert flag.raised and (tmp_path / "job" / "stop").exists()
    flag.lower()
    assert not flag.raised
    flag.lower()  # lowered already: nothing to do


def test_a_ppo_run_whose_flag_is_raised_stops_at_its_next_evaluation_with_its_last_network(tmp_path):
    folder = tmp_path / "runs" / "stopped"
    StopFlag(folder).raiseFlag()
    config = TrainConfig(
        side=ToySide.runner,
        runLabel="stopped",
        episode="short",
        envs=1,
        seed=0,
        evalGames=2,
        network=NetworkSpec.of("mlp", hidden=8),
        ppo=PPOConfig(collectSteps=256, buffer=256),
        schedule=PPOSchedule(budget=256 * 4, evalEvery=256, patience=0),
    )
    result = train.run(TrainRequest(game=GAME, config=config, folder=folder))
    assert result.stopped == "stopped on request after 0 decisions" and len(result.evaluations) == 1
    assert result.last == folder / "last.pt" and result.last.exists()  # the run's folder is the one asked for


def test_a_league_whose_flag_is_raised_stops_after_the_generation_under_way(tmp_path):
    league = newLeague(tmp_path, trainer=RaisingTrainer(tmp_path))
    league.run(3)
    assert len(league.registry.generations.all(finishedOnly=True)) == 1


class RaisingTrainer(FakeTrainer):
    """A fake trainer that raises the league's stop flag as its first generation's main trains."""

    def __init__(self, tmp_path):
        super().__init__(tmp_path / "runs")
        self.flag = StopFlag(tmp_path / "league")

    def __call__(self, request):
        if request.generation == 1 and request.role == Role.main:
            self.flag.raiseFlag()
        return super().__call__(request)
