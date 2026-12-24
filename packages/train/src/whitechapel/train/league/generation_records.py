from datetime import datetime

from sqlalchemy import select

from whitechapel.core.side import Side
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
    StartMix,
)
from whitechapel.train.league.record_set import RecordSet


class GenerationRecords(RecordSet):
    """The league's history: its milestones, its generations with their start
    mixes, and each generation's runs (best responses) with the exploiters' verdicts."""

    # ---------- milestones ----------

    def passed(self, milestone: Milestone) -> bool:
        return self.session.get(Flag, milestone.value) is not None

    def mark(self, milestone: Milestone) -> None:
        self.session.merge(Flag(key=milestone.value))
        self._commit()

    # ---------- generations ----------

    def open(self) -> Generation:
        """The unfinished generation (one a crash interrupted), or a new one."""
        generation = self.unfinished()
        if generation is None:
            generation = Generation()
            self.session.add(generation)
            self._commit()
        return generation

    def unfinished(self) -> Generation | None:
        """The generation under way (or one a crash interrupted), if any: `open` without making one."""
        query = select(Generation).where(Generation.finished.is_(None)).order_by(Generation.id).limit(1)
        return self.session.scalars(query).first()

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

    def response(self, generation: int, side: Side, role: Role = Role.main) -> BestResponse | None:
        query = select(BestResponse).where(
            BestResponse.generationId == generation, BestResponse.side == side.value, BestResponse.role == Role(role)
        )
        return self.session.scalars(query).first()

    def responses(self, side: Side | None = None, role: Role | None = None) -> list[BestResponse]:
        query = select(BestResponse).order_by(BestResponse.generationId, BestResponse.side, BestResponse.role)
        if side is not None:
            query = query.where(BestResponse.side == side.value)
        if role is not None:
            query = query.where(BestResponse.role == Role(role))
        return list(self.session.scalars(query))

    def lastRun(self, side: Side, role: Role) -> BestResponse | None:
        """The side's last finished run in that role."""
        runs = [r for r in self.responses(side, role) if r.run is not None]
        return runs[-1] if runs else None

    def runsSinceReset(self, side: Side, role: Role, generation: int) -> int:
        """How many runs the side's learner in that role has trained since it
        last started from the base network, counting this generation's: a run
        that didn't reset it is continued by the next."""
        runs = [r for r in self.responses(side, role) if r.run is not None and r.generationId < generation]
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

    def startRun(self, slot: LearnerSlot, parent: int | None, init: str) -> BestResponse:
        """A new training run for the slot; an interrupted one starts over."""
        response = self.response(slot.generation, slot.side, slot.role)
        if response is None:
            response = BestResponse(generationId=slot.generation, side=slot.side.value, role=Role(slot.role))
            self.session.add(response)
        response.parentId, response.init, response.started = parent, init, datetime.now()
        self._commit()
        return response

    def finishRun(self, responseId: int, finished: FinishedRun) -> None:
        response = self.session.get_one(BestResponse, responseId)
        response.run, response.path = finished.run, finished.path
        response.lastRate, response.randomRate, response.trained = (
            finished.lastRate,
            finished.randomRate,
            datetime.now(),
        )
        self._commit()

    def addChampion(self, response: BestResponse) -> Player:
        """The run's last checkpoint joins the population, in one transaction with
        the record that it did (so a resumed generation adds it only once)."""
        champion = Player(
            side=response.side,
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
