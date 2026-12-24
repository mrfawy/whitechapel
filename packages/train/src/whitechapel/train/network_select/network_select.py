import json
import logging
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np

from whitechapel.agents.checkpoint import Checkpoint
from whitechapel.core.game import Game
from whitechapel.core.metrics import WIN
from whitechapel.core.side import Side
from whitechapel.train import nash, parallel_runs, paths
from whitechapel.train.curriculum.stages import warmUpRun
from whitechapel.train.curriculum.verdict import copyPassed
from whitechapel.train.curriculum.warm_up_side import WarmUpSide
from whitechapel.train.imitation.shared_demonstrations import SharedDemonstrations
from whitechapel.train.matches.match_job import MatchJob
from whitechapel.train.network_select.candidate import Candidate
from whitechapel.train.network_select.copy_record import CopyRecord
from whitechapel.train.network_select.network_select_config import NetworkSelectConfig
from whitechapel.train.network_select.network_select_report import networkSelectReport
from whitechapel.train.network_select.round_record import RoundRecord
from whitechapel.train.network_select.selection_workers import SelectionWorkers
from whitechapel.train.network_select.training_record import TrainingRecord
from whitechapel.train.ppo_schedule import PPOSchedule
from whitechapel.train.run_job import RunJob
from whitechapel.train.train_config import TrainConfig
from whitechapel.train.train_request import TrainRequest
from whitechapel.train.weighted_opponent import WeightedOpponent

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
    it was on. The trainers of the warm-up's imitate runs (one recording per
    side, shared) and of the PPO rounds, and the match player, are injected
    (SelectionWorkers; tests pass fakes)."""

    def __init__(
        self, config: NetworkSelectConfig, game: Game, workers: SelectionWorkers | None = None, root: Path | None = None
    ):
        if config.sides != game.sides:
            raise ValueError(f"network selection {config.name} is not between {game.name}'s sides")
        workers = workers or SelectionWorkers()
        self.config, self.game = config, game
        self.imitator = workers.imitator or SharedDemonstrations()
        self.trainer, self.matches = workers.trainer, workers.matches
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
        for candidate in self.config.candidates:
            self.warmUp(candidate)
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

    def warmUp(self, candidate: Candidate) -> CopyRecord:
        """The candidate's warm-up copy of the side's teacher, made once: an
        imitate run, as a league's warm-up is (curriculum/stages.py)."""
        out = self.warmUpPath(candidate)
        record = out.with_suffix(".json")
        if record.exists():
            return CopyRecord.load(record)
        log.info(f"{candidate.id} ({candidate.network.name}): the warm-up copy")
        side, config = candidate.side, self.config
        warm = WarmUpSide(candidate.network, config.imitateOf(side), rewards=config.rewardsOf(side))
        run = warmUpRun(self.game, side, warm, config.pools.get(side.opponent.value, ()), config.seed)
        result = self.imitator(
            TrainRequest(
                game=self.game,
                config=replace(run, runLabel=f"{config.name}-warm-up-{candidate.id}"),
                checkpoints=self.folder / "runs",
            )
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(result.last, out)
        checkpoint = Checkpoint.load(out)
        weights = sum(t.numel() for t in [*checkpoint.actor.values(), *checkpoint.critic.values()])
        copied = CopyRecord(
            candidate.network.name,
            weights,
            result.lastRate,
            result.teacherRate or 0.0,
            result.agreement or 0.0,
            copyPassed(result),
            result.seconds / 60,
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
            trainingOpponents = self._trainingOpponents(side, last)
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
                        config=replace(
                            self.trainConfig(number, candidate, last),
                            trainingOpponents=trainingOpponents,
                            runLabel=prefix,
                        ),
                        checkpoints=self.folder / "runs",
                    )
                )
        log.info(f"round {number}: {len(jobs)} candidates to train, {config.budget:,} decisions each")
        for job, result in parallel_runs.trainJobs(self.game, jobs, config.parallel, self.trainer):
            candidate = training[job.config.runLabel]
            out = self.checkpointPath(candidate, number)
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(result.last, out)
            record = TrainingRecord(
                candidate.id, number, job.config.schedule.budget, result.run, str(out), result.seconds / 60
            )
            record.save(self.trainingPath(number, candidate))
            checkpoints[candidate.id] = str(out)
        return checkpoints

    def _trainingOpponents(self, side: Side, last: RoundRecord) -> tuple[WeightedOpponent, ...]:
        """The other side's candidates `side`'s train against after round `last`:
        those its Nash mix (with epsilon) gives weight, by that weight."""
        opponents = self.config.of(side.opponent)
        weights = last.opponentMix(side.opponent, self.config.epsilon)
        return tuple(
            WeightedOpponent(last.checkpoints[opponents[k].id], float(weight))
            for k, weight in enumerate(weights)
            if weight > 0
        )

    def trainConfig(self, number: int, candidate: Candidate, last: RoundRecord) -> TrainConfig:
        """A candidate's run: PPO on whole games, the whole budget (patience 0:
        all are compared at the same experience), evaluated once at its end."""
        config = self.config
        return TrainConfig(
            side=candidate.side,
            opponentLabel="nash-mix",
            episode=self.game.episodes[-1],
            envs=config.envs,
            evalGames=config.games,
            seed=config.trainSeed(number, candidate),
            rewards=config.rewardsOf(candidate.side) or self.game.defaultRewards(),  # on the run's record
            start=last.checkpoints[candidate.id],
            ppo=config.ppoOf(candidate.side),
            schedule=PPOSchedule(budget=config.budget, evalEvery=config.budget, patience=0),
        )

    def evaluate(self, number: int, checkpoints: dict[str, str], history: list[RoundRecord]) -> RoundRecord:
        """Round `number`'s payoff matrix, Nash mixes and drops. Every pairing
        plays the same games in every round, so only those between candidates
        still in, one of them trained this round, are played again."""
        config, previous = self.config, history[-1] if history else None
        firstIds, secondIds = (tuple(c.id for c in config.of(side)) for side in self.game.sides)
        dropped = dict(previous.dropped) if previous is not None else {}
        wins = np.zeros((len(firstIds), len(secondIds))) if previous is None else np.array(previous.matrix)
        gamesFile = self.gamesPath(number)
        played: dict[str, float] = json.loads(gamesFile.read_text()) if gamesFile.exists() else {}
        jobs = self._pairings(checkpoints, previous, played, wins)
        self._play(number, jobs, wins, played)
        firstNash, secondNash, value = _solveAlive(wins, firstIds, secondIds, dropped)
        record = RoundRecord(
            self.game.sides,
            number,
            config.games,
            firstIds,
            secondIds,
            checkpoints,
            tuple(tuple(row) for row in wins.tolist()),
            firstNash,
            secondNash,
            value,
            dropped,
        )
        record = self.withDrops(record, history)
        record.save(self.roundPath(number))
        self.gamesPath(number).unlink(missing_ok=True)
        return record

    def _pairings(
        self, checkpoints: dict[str, str], previous: RoundRecord | None, played: dict[str, float], wins: np.ndarray
    ) -> dict[MatchJob, tuple[int, int, str]]:
        """The round's pairings still to play, each with its cell and name; those
        already played this round (a stopped round) go into `wins` instead."""
        config = self.config
        firstIds, secondIds = (tuple(c.id for c in config.of(side)) for side in self.game.sides)
        dropped = dict(previous.dropped) if previous is not None else {}
        changed = _changed(checkpoints, previous)
        jobs: dict[MatchJob, tuple[int, int, str]] = {}
        for r, firstId in enumerate(firstIds):
            for c, secondId in enumerate(secondIds):
                pairing = f"{firstId} {secondId}"
                if pairing in played:
                    wins[r, c] = played[pairing]
                elif _playsAgain(firstId, secondId, dropped, changed):
                    job = MatchJob(checkpoints[firstId], checkpoints[secondId], config.games, config.matrixSeed)
                    jobs[job] = (r, c, pairing)
        return jobs

    def _play(
        self, number: int, jobs: dict[MatchJob, tuple[int, int, str]], wins: np.ndarray, played: dict[str, float]
    ) -> None:
        """Play the round's pairings, each into the matrix and the round's games
        file as it ends (a stopped round resumes)."""
        config = self.config
        log.info(f"round {number}: {len(jobs)} pairings to play, {config.games} games each")
        for job, result in self.matches(self.game, list(jobs), config.envs * config.parallel):
            r, c, pairing = jobs[job]
            wins[r, c] = played[pairing] = result.rate(WIN, self.game.sides[0])
            self.gamesPath(number).parent.mkdir(parents=True, exist_ok=True)
            self.gamesPath(number).write_text(json.dumps(played) + "\n")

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


def _playsAgain(firstId: str, secondId: str, dropped: dict[str, int], changed: set[str]) -> bool:
    """Whether a pairing plays this round: both still in, and one of them trained."""
    bothIn = firstId not in dropped and secondId not in dropped
    return bothIn and (firstId in changed or secondId in changed)


def _solveAlive(
    wins: np.ndarray, firstIds: tuple[str, ...], secondIds: tuple[str, ...], dropped: dict[str, int]
) -> tuple[tuple[float, ...], tuple[float, ...], float]:
    """Each side's Nash mix over its candidates still in (0 for those dropped), and the game's value."""
    firstIn = [r for r, name in enumerate(firstIds) if name not in dropped]
    secondIn = [c for c, name in enumerate(secondIds) if name not in dropped]
    firstMix, secondMix, value = nash.solve(wins[np.ix_(firstIn, secondIn)])
    firstNash, secondNash = np.zeros(len(firstIds)), np.zeros(len(secondIds))
    firstNash[firstIn], secondNash[secondIn] = firstMix, secondMix
    return tuple(firstNash.tolist()), tuple(secondNash.tolist()), value


def _changed(checkpoints: dict[str, str], previous: RoundRecord | None) -> set[str]:
    """The candidates whose checkpoint changed since the previous round (all of them in round 0)."""
    if previous is None:
        return set(checkpoints)
    return {name for name, path in checkpoints.items() if path != previous.checkpoints[name]}
