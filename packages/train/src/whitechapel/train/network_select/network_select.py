import functools
import json
import logging
import shutil
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from whitechapel import agents
from whitechapel.agents.checkpoint import Checkpoint
from whitechapel.core.game import Game
from whitechapel.core.metrics import WIN
from whitechapel.train import paths, train
from whitechapel.train.curriculum.stages import warmUpStage
from whitechapel.train.imitation.imitation_stage import ImitationStage
from whitechapel.train.imitation.imitator import Imitator
from whitechapel.train.imitation.shared_demonstrations import SharedDemonstrations
from whitechapel.train.imports import importsBySide
from whitechapel.train.league import nash, runs
from whitechapel.train.league.league_train_request import LeagueTrainRequest
from whitechapel.train.league.match_job import MatchJob
from whitechapel.train.league.match_player import MatchPlayer
from whitechapel.train.league.matches import playJobs
from whitechapel.train.league.models import Role
from whitechapel.train.league.policy_maker import PolicyMaker
from whitechapel.train.league.run_job import RunJob
from whitechapel.train.network_select.candidate import Candidate
from whitechapel.train.network_select.copy_record import CopyRecord
from whitechapel.train.network_select.network_select_config import NetworkSelectConfig
from whitechapel.train.network_select.network_select_report import networkSelectReport
from whitechapel.train.network_select.round_record import RoundRecord
from whitechapel.train.network_select.training_record import TrainingRecord
from whitechapel.train.ppo_config import PPOConfig
from whitechapel.train.train_config import TrainConfig
from whitechapel.train.trainer import Trainer

log = logging.getLogger(__name__)


class NetworkSelect:
    """Runs a NetworkSelectConfig in its folder (training/network_selections/<name>/):

    1. every candidate's warm-up copy, all of a side from the same recording;
    2. round 0: every candidate of the game's first side plays every one of
       its second, and the payoff matrix gives each side's Nash mix;
    3. each round: every candidate still in trains on from its checkpoint, the
       same budget, against the other side's Nash mix (frozen at the round's
       start, with a share spread evenly); then the pairings are played again
       and the mixes recomputed; a candidate clearly behind its side's best for
       `dropAfter` rounds in a row is dropped, down to `finalists`;
    4. until the mixes are stable or the rounds run out.

    Every step is saved as it ends, so a stopped selection resumes at the step
    it was on. The imitator, trainer, match player and policy maker are
    injected (tests pass fakes); the real policy maker is agents.makePolicy
    for `game`."""

    def __init__(
        self,
        config: NetworkSelectConfig,
        game: Game,
        imitator: Imitator | None = None,
        trainer: Trainer[LeagueTrainRequest] = train.run,
        matches: MatchPlayer = playJobs,
        makePolicy: PolicyMaker | None = None,
        root: Path | None = None,
    ):
        if config.sides != game.sides:
            raise ValueError(f"network selection {config.name} is not between {game.name}'s sides")
        self.config, self.game = config, game
        self.imitator = SharedDemonstrations() if imitator is None else imitator
        self.trainer, self.matches = trainer, matches
        self.makePolicy: PolicyMaker = makePolicy or functools.partial(agents.makePolicy, game)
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
        """The pairings of round `number` played so far, while it is played."""
        return self.folder / "rounds" / f"r{number}-games.json"

    def run(self) -> str:
        """The selection to its end; returns why it ended."""
        self.keepCandidates()
        bySide = importsBySide(self.game, list(self.config.imports))
        stages = {side: warmUpStage(self.game, side).withImports(side, bySide) for side in self.game.sides}
        for candidate in self.config.candidates:
            self.warmUp(candidate, stages[candidate.side])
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
        """The candidate's warm-up copy of the side's teacher, made once."""
        out = self.warmUpPath(candidate)
        record = out.with_suffix(".json")
        if record.exists():
            return CopyRecord.load(record)
        log.info(f"{candidate.id} ({candidate.network.name}): the warm-up copy")
        started = time.time()
        result = self.imitator(self.game, stage, candidate.side, candidate.network, self.config.seed, out)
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
        each on from its checkpoint against the other side's mix as it was
        after round `number - 1`. Returns every candidate's checkpoint after it."""
        config = self.config
        checkpoints = dict(last.checkpoints)
        jobs: list[RunJob] = []
        training: dict[str, Candidate] = {}
        for side in self.game.sides:
            opponents = config.of(side.opponent)
            weights = last.opponentMix(side.opponent, config.epsilon)
            playing = [k for k, weight in enumerate(weights) if weight > 0]
            for candidate in config.of(side):
                if candidate.id not in last.alive(side):
                    continue
                path = self.trainingPath(number, candidate)
                if path.exists():
                    checkpoints[candidate.id] = TrainingRecord.load(path).checkpoint
                    continue
                prefix = f"{config.name}-r{number}-{candidate.id}"
                training[prefix] = candidate
                jobs.append(
                    RunJob(
                        responseId=config.candidates.index(candidate),
                        config=self.trainConfig(number, candidate, last),
                        opponentSpecs=tuple(last.checkpoints[opponents[k].id] for k in playing),
                        weights=tuple(float(weights[k]) for k in playing),
                        runPrefix=prefix,
                        checkpoints=self.folder / "runs",
                        generation=number,
                        role=Role.main,  # a lineage trained on against the other side's Nash mix
                    )
                )
        log.info(f"round {number}: {len(jobs)} candidates to train, {config.budget:,} decisions each")
        for job, result in runs.trainJobs(self.game, jobs, config.parallel, self.trainer, self.makePolicy):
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

    def trainConfig(self, number: int, candidate: Candidate, last: RoundRecord) -> TrainConfig:
        """A candidate's run: whole games, the whole budget, evaluated once at its end."""
        config = self.config
        return TrainConfig(
            side=candidate.side,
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
            ppo=PPOConfig(learningRate=config.learningRate),
        )

    def evaluate(self, number: int, checkpoints: dict[str, str], history: list[RoundRecord]) -> RoundRecord:
        """Round `number`'s payoff matrix, Nash mixes and drops. Every pairing
        plays the same games in every round, so only those between candidates
        still in, one of them trained this round, are played again."""
        config = self.config
        previous = history[-1] if history else None
        first, second = self.game.sides
        firstIds, secondIds = (tuple(c.id for c in config.of(side)) for side in self.game.sides)
        dropped = dict(previous.dropped) if previous is not None else {}
        changed = (
            set(checkpoints)
            if previous is None
            else {name for name, path in checkpoints.items() if path != previous.checkpoints[name]}
        )
        wins = np.zeros((len(firstIds), len(secondIds))) if previous is None else np.array(previous.matrix)
        played: dict[str, float] = {}
        if self.gamesPath(number).exists():
            played = json.loads(self.gamesPath(number).read_text())
        jobs: dict[MatchJob, tuple[int, int, str]] = {}
        for r, firstId in enumerate(firstIds):
            for c, secondId in enumerate(secondIds):
                pairing = f"{firstId} {secondId}"
                if pairing in played:
                    wins[r, c] = played[pairing]
                elif firstId not in dropped and secondId not in dropped and (firstId in changed or secondId in changed):
                    job = MatchJob(checkpoints[firstId], checkpoints[secondId], config.games, config.matrixSeed)
                    jobs[job] = (r, c, pairing)
        log.info(f"round {number}: {len(jobs)} pairings to play, {config.games} games each")
        for job, result in self.matches(self.game, list(jobs), config.envs * config.parallel):
            r, c, pairing = jobs[job]
            wins[r, c] = played[pairing] = result.rate(WIN, first)
            self.gamesPath(number).parent.mkdir(parents=True, exist_ok=True)
            self.gamesPath(number).write_text(json.dumps(played) + "\n")
        firstIn = [r for r, name in enumerate(firstIds) if name not in dropped]
        secondIn = [c for c, name in enumerate(secondIds) if name not in dropped]
        firstMix, secondMix, value = nash.solve(wins[np.ix_(firstIn, secondIn)])
        firstNash, secondNash = np.zeros(len(firstIds)), np.zeros(len(secondIds))
        firstNash[firstIn], secondNash[secondIn] = firstMix, secondMix
        record = RoundRecord(
            (first, second),
            number,
            config.games,
            firstIds,
            secondIds,
            checkpoints,
            tuple(tuple(row) for row in wins.tolist()),
            tuple(firstNash.tolist()),
            tuple(secondNash.tolist()),
            min(1.0, max(0.0, value)),  # the solver's 0 can come out as -0
            dropped,
        )
        record = self.withDrops(record, history)
        record.save(self.roundPath(number))
        self.gamesPath(number).unlink(missing_ok=True)
        return record

    def withDrops(self, record: RoundRecord, history: list[RoundRecord]) -> RoundRecord:
        """The record with the candidates dropped after its round: those clearly
        behind their side's best in it and in the rounds before it, `dropAfter`
        rounds in all, the strongest of them kept while that leaves fewer than
        `finalists` in play."""
        config = self.config
        recent = [*history, record][-config.dropAfter :]
        if len(recent) < config.dropAfter:
            return record
        dropped = dict(record.dropped)
        for side in self.game.sides:
            behind = set.intersection(*(r.behind(side) for r in recent))
            rates = dict(zip(record.ids(side), record.strengths()[side][0], strict=True))
            room = len(record.alive(side)) - config.finalists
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
            rounds.append(RoundRecord.load(self.roundPath(len(rounds)), self.game.sides))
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
