from datetime import datetime

from sqlalchemy import delete, select

from whitechapel.core.population import Population
from whitechapel.train.league.finished_run import FinishedRun
from whitechapel.train.league.learner_slot import LearnerSlot
from whitechapel.train.league.models import (
    BestResponse,
    ExploiterVerdict,
    Flag,
    Generation,
    Milestone,
    Player,
    PlayerKind,
    Role,
    RunOpponent,
    StartMix,
)
from whitechapel.train.league.record_set import RecordSet
from whitechapel.train.matches.comparison import Comparison


class GenerationRecords(RecordSet):
    """The league's history: its milestones, its generations with their start
    mixes, and each generation's runs (best responses) with their opponents and
    verdicts, and the exploiters' verdicts."""

    # ---------- milestones ----------

    def passed(self, milestone: Milestone) -> bool:
        return self.session.get(Flag, milestone.value) is not None

    def mark(self, milestone: Milestone) -> None:
        self.session.merge(Flag(key=milestone.value))
        self._commit()

    # ---------- generations ----------

    def open(self) -> Generation:
        """The unfinished generation (one a crash interrupted), or a new one."""
        query = select(Generation).where(Generation.finished.is_(None)).order_by(Generation.id).limit(1)
        generation = self.session.scalars(query).first()
        if generation is None:
            generation = Generation()
            self.session.add(generation)
            self._commit()
        return generation

    def finish(self, generationId: int, value: float) -> None:
        generation = self.session.get_one(Generation, generationId)
        generation.value, generation.finished = value, datetime.now()
        self._commit()

    def all(self, *, finishedOnly: bool = False) -> list[Generation]:
        query = select(Generation).order_by(Generation.id)
        if finishedOnly:
            query = query.where(Generation.finished.is_not(None))
        return list(self.session.scalars(query))

    def recordStartMix(self, generation: int, weights: dict[int, float]) -> None:
        """The Nash mix the generation starts from: every active player's weight, by id."""
        for playerId, weight in weights.items():
            self.session.merge(StartMix(generationId=generation, playerId=playerId, weight=weight))
        self._commit()

    def startMix(self, generation: int) -> dict[int, float]:
        """The generation's start mix by player id (empty if none was recorded)."""
        query = select(StartMix).where(StartMix.generationId == generation)
        return {row.playerId: row.weight for row in self.session.scalars(query)}

    # ---------- runs ----------

    def response(self, generation: int, population: Population, role: Role = Role.main) -> BestResponse | None:
        query = select(BestResponse).where(
            BestResponse.generationId == generation,
            BestResponse.population == population.name,
            BestResponse.role == Role(role),
        )
        return self.session.scalars(query).first()

    def responses(self, population: Population | None = None, role: Role | None = None) -> list[BestResponse]:
        query = select(BestResponse).order_by(BestResponse.generationId, BestResponse.population, BestResponse.role)
        if population is not None:
            query = query.where(BestResponse.population == population.name)
        if role is not None:
            query = query.where(BestResponse.role == Role(role))
        return list(self.session.scalars(query))

    def lastRun(self, population: Population, role: Role) -> BestResponse | None:
        """The population's last finished run in that role."""
        runs = [r for r in self.responses(population, role) if r.run is not None]
        return runs[-1] if runs else None

    def runsSinceReset(self, population: Population, role: Role, generation: int) -> int:
        """How many runs the population's learner in that role has trained since
        it last started from the base network, counting this generation's: a run
        that didn't reset it is continued by the next."""
        runs = [r for r in self.responses(population, role) if r.run is not None and r.generationId < generation]
        count = 1
        for run in reversed(runs):
            if self.resets(run):
                break
            count += 1
        return count

    def resets(self, run: BestResponse) -> bool:
        """Whether the learner went back to the base network after this run (every finished generation's is judged)."""
        verdict = self.verdict(run.id)
        if verdict is None or verdict.resets is None:
            raise ValueError(f"run {run.run} has no verdict")
        return verdict.resets

    def startRun(self, slot: LearnerSlot, parent: int | None, init: str, opponents: dict[int, float]) -> BestResponse:
        """A new training run for the slot, against `opponents` (each one's
        share of its games, by player id); an interrupted one starts over."""
        response = self.response(slot.generation, slot.population, slot.role)
        if response is None:
            response = BestResponse(generationId=slot.generation, population=slot.population.name, role=Role(slot.role))
            self.session.add(response)
        response.parentId, response.init, response.started = parent, init, datetime.now()
        self.session.flush()
        self.session.execute(delete(RunOpponent).where(RunOpponent.responseId == response.id))
        self.session.add_all(RunOpponent(responseId=response.id, playerId=i, weight=w) for i, w in opponents.items())
        self._commit()
        return response

    def opponents(self, responseId: int) -> dict[int, float]:
        """The run's opponents, each one's share of its games by player id, in the order they joined."""
        query = select(RunOpponent).where(RunOpponent.responseId == responseId).order_by(RunOpponent.playerId)
        return {row.playerId: row.weight for row in self.session.scalars(query)}

    def finishRun(self, responseId: int, finished: FinishedRun) -> None:
        response = self.session.get_one(BestResponse, responseId)
        response.run, response.path, response.trained = finished.run, finished.path, datetime.now()
        self._commit()

    def recordRunVerdict(self, responseId: int, verdict: Comparison) -> None:
        """The run's verdict: its end network (the candidate) against its start network (the incumbent)."""
        if verdict.incumbent is None:
            raise ValueError("a run's verdict compares its end network with its start network")
        response = self.session.get_one(BestResponse, responseId)
        response.endRate, response.startRate = verdict.candidate.rate, verdict.incumbent.rate
        response.verdictGames, response.noise, response.result = (
            verdict.candidate.games,
            verdict.noise,
            verdict.difference,
        )
        self._commit()

    def addChampion(self, response: BestResponse) -> Player:
        """The run's last checkpoint joins the population, in one transaction with
        the record that it did (so a resumed generation adds it only once)."""
        champion = Player(
            population=response.population,
            kind=PlayerKind.network,
            name=response.run,
            path=response.path,
            parentId=response.parentId,
            generation=response.generationId,
            role=response.role,
        )
        self.session.add(champion)
        self.session.flush()
        response.championId = champion.id
        self._commit()
        return champion

    # ---------- exploiters' verdicts ----------

    def verdict(self, responseId: int) -> ExploiterVerdict | None:
        """What an exploiter's run found and decided; None before its probe (or for a main)."""
        return self.session.get(ExploiterVerdict, responseId)

    def recordProbe(self, responseId: int, *, mixRate: float, probeRate: float, curriculum: bool) -> None:
        """A main exploiter's probe, before it trains; a run that starts over probes again."""
        self.session.merge(
            ExploiterVerdict(responseId=responseId, mixRate=mixRate, probeRate=probeRate, curriculum=curriculum)
        )
        self._commit()

    def recordJudgement(
        self,
        responseId: int,
        *,
        joins: bool,
        resets: bool,
        checkRate: float | None = None,
        exploited: bool | None = None,
    ) -> None:
        """Whether the run's snapshot joins and the learner resets (a main exploiter's with its check)."""
        verdict = self.verdict(responseId) or ExploiterVerdict(responseId=responseId)
        verdict.checkRate, verdict.exploited, verdict.joins, verdict.resets = checkRate, exploited, joins, resets
        self.session.add(verdict)
        self._commit()
