import functools
import json
import logging
import shutil
import time
from dataclasses import replace
from itertools import chain
from pathlib import Path

import numpy as np

from whitechapel import agents
from whitechapel.agents.checkpoint import Checkpoint
from whitechapel.core.game import Game
from whitechapel.core.metrics import WIN
from whitechapel.core.population import population, populationsOf
from whitechapel.train import parallel_runs, paths
from whitechapel.train.curriculum.stages import warmUpStage
from whitechapel.train.imitation.imitation_stage import ImitationStage
from whitechapel.train.imitation.imitation_task import ImitationTask
from whitechapel.train.imitation.shared_demonstrations import SharedDemonstrations
from whitechapel.train.matches.match_job import MatchJob
from whitechapel.train.network_select.candidate import Candidate
from whitechapel.train.network_select.copy_record import CopyRecord
from whitechapel.train.network_select.network_select_config import NetworkSelectConfig
from whitechapel.train.network_select.network_select_report import networkSelectReport
from whitechapel.train.network_select.pairing import Pairing
from whitechapel.train.network_select.payoff_matrix import PayoffMatrix
from whitechapel.train.network_select.round_record import RoundRecord
from whitechapel.train.network_select.selection_workers import SelectionWorkers
from whitechapel.train.network_select.training_record import TrainingRecord
from whitechapel.train.policy_maker import PolicyMaker
from whitechapel.train.run_job import RunJob
from whitechapel.train.train_config import TrainConfig

log = logging.getLogger(__name__)


class NetworkSelect:
    """Runs a NetworkSelectConfig in its folder (training/network_selections/<name>/):

    1. every candidate's warm-up copy, all of a population from the same recording;
    2. round 0: every candidate of the game's first population plays every one
       of its opponents' (payoff_matrix.py: in a symmetric game, every other
       candidate of its one population, from both seats), and the payoff
       matrix gives each population's Nash mix (a symmetric game's one);
    3. each round: every candidate still in trains on from its checkpoint, the
       same budget, against its opponents' Nash mix (frozen at the round's
       start, with a share spread evenly); then the pairs are played again
       and the mixes recomputed; a candidate clearly behind its population's
       best for `dropAfter` rounds in a row is dropped, down to `finalists`;
    4. until the mixes are stable or the rounds run out.

    Every step is saved as it ends, so a stopped selection resumes at the step
    it was on. The imitator, trainer, match player and policy maker are
    injected (SelectionWorkers; tests pass fakes)."""

    def __init__(
        self, config: NetworkSelectConfig, game: Game, workers: SelectionWorkers | None = None, root: Path | None = None
    ):
        if config.populations != populationsOf(game):
            raise ValueError(f"network selection {config.name} is not between {game.name}'s populations")
        workers = workers or SelectionWorkers()
        self.config, self.game = config, game
        self.matrix = PayoffMatrix.of(game, config)
        self.imitator = workers.imitator or SharedDemonstrations()
        self.trainer, self.matches = workers.trainer, workers.matches
        self.makePolicy: PolicyMaker = workers.makePolicy or functools.partial(agents.makePolicy, game)
        self.folder = (paths.NETWORK_SELECTIONS if root is None else Path(root)) / config.name

    def warmUpPath(self, candidate: Candidate) -> Path:
        return self.folder / "warm-up" / f"{candidate.id}.pt"

    def checkpointPath(self, candidate: Candidate, number: int) -> Path:
        return self.folder / "checkpoints" / f"{candidate.id}-r{number}.pt"

    def trainingPath(self, number: int, candidate: Candidate) -> Path:
        return self.folder / "training" / f"r{number}-{candidate.id}.json"

    def roundPath(self, number: int) -> Path:
        return self.folder / "rounds" / f"r{number}.json"

    def gamesPath(self, number: int) -> Path:
        """The pairings of round `number` played so far, while it is played:
        each one's first seat's win rate, by pairing name."""
        return self.folder / "rounds" / f"r{number}-games.json"

    def run(self) -> str:
        """The selection to its end; returns why it ended."""
        self.keepCandidates()
        stages = {p.name: warmUpStage(self.game, p, self.config.roles) for p in self.config.populations}
        for candidate in self.config.candidates:
            self.warmUp(candidate, stages[candidate.population])
        rounds = self.rounds()
        if not rounds:
            start = {candidate.id: str(self.warmUpPath(candidate)) for candidate in self.config.candidates}
            rounds.append(self.evaluate(0, start, []))
            self.writeReport()
        while (reason := self.stopReason(rounds)) is None:
            number = len(rounds)
            rounds.append(self.evaluate(number, self.train(number, rounds[-1]), rounds))
            self.writeReport()
        log.info(f"network selection {self.config.name}: {reason}")
        return reason

    def keepCandidates(self) -> None:
        """The candidates' ids and networks, kept at the start: a resumed
        selection must have the same, since its records use the ids."""
        path = self.folder / "candidates.json"
        names = {candidate.id: candidate.network.name for candidate in self.config.candidates}
        if not path.exists():
            self.folder.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(names, indent=1) + "\n")
        elif json.loads(path.read_text()) != names:
            raise ValueError(
                f"network selection {self.config.name} has other candidates ({path}): a new grid needs a new name"
            )

    def warmUp(self, candidate: Candidate, stage: ImitationStage) -> CopyRecord:
        """The candidate's warm-up copy of its population's teacher, made once."""
        out = self.warmUpPath(candidate)
        record = out.with_suffix(".json")
        if record.exists():
            return CopyRecord.load(record)
        log.info(f"{candidate.id} ({candidate.network.name}): the warm-up copy")
        started = time.time()
        players = population(self.game, candidate.population)
        result = self.imitator(self.game, ImitationTask(stage, players, candidate.network, self.config.seed), out)
        checkpoint = Checkpoint.load(out)
        weights = sum(t.numel() for t in [*checkpoint.actor.values(), *checkpoint.critic.values()])
        copied = CopyRecord(
            candidate.network.name,
            weights,
            result.rate,
            result.teacherRate,
            result.agreement,
            result.passed,
            (time.time() - started) / 60,
        )
        copied.save(record)
        return copied

    def train(self, number: int, last: RoundRecord) -> dict[str, str]:
        """Round `number`'s training: every candidate still in, the same budget,
        each on from its checkpoint against its opponents' mix as it was after
        round `number - 1`. Returns every candidate's checkpoint after it."""
        config = self.config
        checkpoints = dict(last.checkpoints)
        jobs: list[RunJob] = []
        training: dict[str, Candidate] = {}
        for players in config.populations:
            for candidate in config.of(players):
                if candidate.id not in last.alive(players):
                    continue
                path = self.trainingPath(number, candidate)
                if path.exists():
                    checkpoints[candidate.id] = TrainingRecord.load(path).checkpoint
                    continue
                job = self.runJob(number, candidate, last)
                training[job.runPrefix] = candidate
                jobs.append(job)
        log.info(f"round {number}: {len(jobs)} candidates to train, {config.budget:,} decisions each")
        for job, result in parallel_runs.trainJobs(self.game, jobs, config.parallel, self.trainer, self.makePolicy):
            candidate = training[job.runPrefix]
            out = self.checkpointPath(candidate, number)
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(result.last, out)
            record = TrainingRecord(
                candidate.id, number, job.config.decisions, result.run, str(out), result.seconds / 60
            )
            record.save(self.trainingPath(number, candidate))
            checkpoints[candidate.id] = str(out)
        return checkpoints

    def runJob(self, number: int, candidate: Candidate, last: RoundRecord) -> RunJob:
        """A candidate's run of round `number`, against its opponents' candidates
        with a share of their mix after `last` (in a symmetric game, its own
        population's, itself among them)."""
        opponents = population(self.game, candidate.population).opponents(self.game)
        weights = last.opponentMix(opponents, self.config.epsilon)
        playing = [k for k, weight in enumerate(weights) if weight > 0]
        ids = last.ids(opponents)
        return RunJob(
            config=self.trainConfig(number, candidate, last),
            opponentSpecs=tuple(last.checkpoints[ids[k]] for k in playing),
            weights=tuple(float(weights[k]) for k in playing),
            runPrefix=f"{self.config.name}-r{number}-{candidate.id}",
            checkpoints=self.folder / "runs",
        )

    def trainConfig(self, number: int, candidate: Candidate, last: RoundRecord) -> TrainConfig:
        """A candidate's run: whole games, the whole budget, evaluated once at its end."""
        config = self.config
        players = population(self.game, candidate.population)
        return TrainConfig(
            population=players,
            opponentLabel="nash-mix",
            episode=self.game.episodes[-1],
            fullBudget=True,
            decisions=config.budget,
            epoch=config.budget,
            envs=config.envs,
            evalEpisodes=config.games,
            seed=config.trainSeed(number, candidate),
            rewards=self.game.defaultRewards(),  # on the run's record
            init=last.checkpoints[candidate.id],
            ppo=config.ppoOf(players),
        )

    def evaluate(self, number: int, checkpoints: dict[str, str], history: list[RoundRecord]) -> RoundRecord:
        """Round `number`'s payoff matrix, Nash mixes and drops. Every pair
        plays the same games in every round, so only those between candidates
        still in, one of them trained this round, are played again."""
        config, previous = self.config, history[-1] if history else None
        dropped = dict(previous.dropped) if previous is not None else {}
        wins = self.matrix.empty() if previous is None else np.array(previous.matrix)
        changed = _changed(checkpoints, previous)
        cells = [
            (r, c)
            for r, c in self.matrix.cells()
            if _playsAgain(self.matrix.rows[r], self.matrix.columns[c], dropped, changed)
        ]
        played = self._play(number, cells, checkpoints)
        for cell in cells:
            self.matrix.fill(wins, cell, played)
        mixes, value = self.matrix.mixes(wins, dropped)
        record = RoundRecord(
            config.populations,
            number,
            config.games,
            {players.name: tuple(c.id for c in config.of(players)) for players in config.populations},
            checkpoints,
            tuple(tuple(row) for row in wins.tolist()),
            mixes,
            value,
            dropped,
        )
        record = self.withDrops(record, history)
        record.save(self.roundPath(number))
        self.gamesPath(number).unlink(missing_ok=True)
        return record

    def _play(self, number: int, cells: list[tuple[int, int]], checkpoints: dict[str, str]) -> dict[str, float]:
        """Play the cells' pairings not played yet this round, each into the
        round's games file as it ends (a stopped round resumes); returns every
        pairing's first seat's win rate, by pairing name."""
        config, gamesFile = self.config, self.gamesPath(number)
        played: dict[str, float] = json.loads(gamesFile.read_text()) if gamesFile.exists() else {}
        pairings = chain.from_iterable(self.matrix.pairings(*cell) for cell in cells)
        jobs: dict[MatchJob, Pairing] = {
            MatchJob(checkpoints[p.first], checkpoints[p.second], p.games, config.matrixSeed): p
            for p in pairings
            if p.name not in played
        }
        log.info(f"round {number}: {len(jobs)} pairings to play, {config.games} games a pair")
        for job, result in self.matches(self.game, list(jobs), config.envs * config.parallel):
            played[jobs[job].name] = result.rate(WIN, self.game.sides[0])
            gamesFile.parent.mkdir(parents=True, exist_ok=True)
            gamesFile.write_text(json.dumps(played) + "\n")
        return played

    def withDrops(self, record: RoundRecord, history: list[RoundRecord]) -> RoundRecord:
        """The record with the candidates dropped after its round: those clearly
        behind their population's best in it and in the rounds before it, `dropAfter`
        rounds in all, the strongest of them kept while that leaves fewer than
        `finalists` in play."""
        config = self.config
        recent = [*history, record][-config.dropAfter :]
        if len(recent) < config.dropAfter:
            return record
        dropped = dict(record.dropped)
        for players in config.populations:
            behind = set.intersection(*(r.behind(players) for r in recent))
            rates = dict(zip(record.ids(players), record.strengths()[players.name][0], strict=True))
            room = len(record.alive(players)) - config.finalists
            for name in sorted(behind, key=lambda i: (rates[i], i))[: max(0, room)]:  # the weakest first
                dropped[name] = record.round
                log.info(f"round {record.round}: {name} dropped, clearly behind for {config.dropAfter} rounds")
        return replace(record, dropped=dropped)

    def stopReason(self, rounds: list[RoundRecord]) -> str | None:
        """Why the rounds end after these, or None to go on."""
        config, done = self.config, len(rounds) - 1
        if done >= config.maxRounds:
            return f"stopped after {done} rounds, the most it runs"
        if done < config.stableRounds:
            return None
        recent = [rounds[i].movedFrom(rounds[i - 1]) for i in range(len(rounds) - config.stableRounds, len(rounds))]
        if max(recent) < config.stableBelow:
            moves = f"the Nash mixes moved under {config.stableBelow} for {config.stableRounds} rounds"
            return f"stable after {done} rounds: {moves}"
        return None

    def rounds(self) -> list[RoundRecord]:
        """The rounds done, in order."""
        rounds = []
        while self.roundPath(len(rounds)).exists():
            rounds.append(RoundRecord.load(self.roundPath(len(rounds)), self.config.populations))
        return rounds

    def copies(self) -> dict[str, CopyRecord]:
        return {
            c.id: CopyRecord.load(self.warmUpPath(c).with_suffix(".json"))
            for c in self.config.candidates
            if self.warmUpPath(c).with_suffix(".json").exists()
        }

    def trainings(self) -> list[TrainingRecord]:
        return [TrainingRecord.load(p) for p in sorted((self.folder / "training").glob("*.json"))]

    def writeReport(self) -> str:
        """The report so far, also saved as report.txt."""
        rounds = self.rounds()
        reason = self.stopReason(rounds) if rounds else None
        report = networkSelectReport(self.config, self.copies(), rounds, self.trainings(), reason)
        self.folder.mkdir(parents=True, exist_ok=True)
        (self.folder / "report.txt").write_text(report + "\n")
        return report


def _playsAgain(one: str, other: str, dropped: dict[str, int], changed: set[str]) -> bool:
    """Whether a pair plays this round: both still in, and one of them trained."""
    bothIn = one not in dropped and other not in dropped
    return bothIn and (one in changed or other in changed)


def _changed(checkpoints: dict[str, str], previous: RoundRecord | None) -> set[str]:
    """The candidates whose checkpoint changed since the previous round (all of them in round 0)."""
    if previous is None:
        return set(checkpoints)
    return {name for name, path in checkpoints.items() if path != previous.checkpoints[name]}
