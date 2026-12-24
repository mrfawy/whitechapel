import shutil
from pathlib import Path

from packages.train.tests.league.fakes.fake_trainer import FakeTrainer
from whitechapel.agents.checkpoint import Checkpoint
from whitechapel.telemetry.evaluation_names import evaluationNetwork
from whitechapel.telemetry.trace import Trace
from whitechapel.telemetry.trace_files import writeTrace
from whitechapel.train.evaluation import Evaluation
from whitechapel.train.league.league_train_request import LeagueTrainRequest
from whitechapel.train.matches import matches
from whitechapel.train.matches.match_job import MatchJob, inOrder
from whitechapel.train.run_outputs import RECORDED, RunOutputs
from whitechapel.train.train_result import TrainResult

SEED = 90_000  # its evaluation's games


class TracedTrainer(FakeTrainer):
    """A FakeTrainer whose runs leave what a real run's diagnosis reads: the
    snapshot (a copy of its start) records a run (its config and start, one
    evaluation after 0 decisions), and that evaluation's games are traced
    (traces/eval-0 in the run's folder): the snapshot against the run's first
    training opponent, `games` real games of the toy."""

    def __init__(self, root: Path, games: int = 2):
        super().__init__(root)
        self.games = games

    def __call__(self, request: LeagueTrainRequest) -> TrainResult:
        result = super().__call__(request)
        config, game = request.config, request.game
        network = evaluationNetwork(result.last.parent, 0)  # the network its evaluation played
        network.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(result.last, network)
        specs = inOrder(config.side, game.sides[0], str(network), config.trainingOpponents[0].spec)
        played = matches.playJob(game, MatchJob(*specs, self.games, SEED, traced=True))
        if played.trace is None:
            raise ValueError("a traced job returns its trace")
        writeTrace(Trace.joined(RunOutputs.traceName(0), [played.trace]), RunOutputs.traceIn(result.last.parent, 0))
        evaluation = Evaluation(0, {"mix": played.tally.record(config.metric, config.side)})
        checkpoint = Checkpoint.load(result.last)
        record = {"run": result.run, "decisions": 0, "init": config.start, "config": config.record()}
        checkpoint.meta = record | {RECORDED: [evaluation.record()]}
        checkpoint.save(result.last)
        checkpoint.save(network)
        return result
