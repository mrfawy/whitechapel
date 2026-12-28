import shutil
from collections.abc import Callable, Iterable
from pathlib import Path
from types import SimpleNamespace

from thoth.agents.paths import checkpointPath, portable
from thoth.core.side import Side
from thoth.train.evaluation_matches import EvaluationMatches
from thoth.train.league.league_train_request import LeagueTrainRequest
from thoth.train.league.models import Role
from thoth.train.matches.match_player import MatchPlayer
from thoth.train.seat_games import SeatGames
from thoth.train.train_result import TrainResult


class FakeTrainer:
    """Stands in for training.train.run: the snapshot is a copy of the
    checkpoint training starts from (start), saved as <checkpoints>/<run>/last.pt
    (the request's folder, else `root`) with
    run = "<runLabel>-<side>", as a real run is named after its label and side.

    `rate`: the run's last evaluation rate, a number or `rate(generation, side,
    role)`. `failOnce`: (generation, side, role) triples whose first run crashes.
    `calls` records every call (also the crashed ones): config, opponents (the
    run's training opponents), runLabel, generation, side, role.

    `matches` (set by ScriptedLeague: the league's scripted matches) plays the
    run's last evaluation, the snapshot against the run's opponents, as a real
    run does; its games are the result's `lastGames` (none without it)."""

    def __init__(
        self,
        root: Path,
        rate: float | Callable[[int, Side, Role], float] = 0.5,
        randomRate: float = 0.1,
        failOnce: Iterable[tuple[int, Side, Role]] = (),
    ):
        self.root = Path(root)
        self.rate = rate
        self.randomRate = randomRate
        self.failOnce = set(failOnce)
        self.calls: list[SimpleNamespace] = []
        self.matches: MatchPlayer | None = None

    def __call__(self, request: LeagueTrainRequest) -> TrainResult:
        config, generation, role = request.config, request.generation, request.role
        side = config.side
        call = SimpleNamespace(config=config, opponents=config.trainingOpponents, runLabel=config.runLabel)
        self.calls.append(SimpleNamespace(**vars(call), generation=generation, side=side, role=role))
        if (generation, side, role) in self.failOnce:
            self.failOnce.discard((generation, side, role))
            raise RuntimeError("training crashed")
        if config.start is None:
            raise ValueError("a league run starts from a checkpoint")
        run = f"{config.runLabel}-{side.value}"
        path = (request.checkpoints or self.root) / run / "last.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(checkpointPath(config.start), path)
        rate = self.rate(generation, side, role) if callable(self.rate) else self.rate
        return TrainResult(
            run,
            best=path.with_name("best.pt"),
            last=path,
            bestRate=rate,
            randomRate=self.randomRate,
            lastRate=rate,
            lastGames=self._lastGames(request, path),
        )

    def _lastGames(self, request: LeagueTrainRequest, snapshot: Path) -> tuple[SeatGames, ...]:
        """The snapshot's games against the run's opponents, by the league's matches."""
        if self.matches is None:
            return ()
        episode = request.config.episode or request.game.episodes[0]  # the matches are scripted: any will do
        evaluation = EvaluationMatches(request.game, request.config, episode, self.matches)
        return tuple(evaluation.played(portable(snapshot), traced=False).seated)
