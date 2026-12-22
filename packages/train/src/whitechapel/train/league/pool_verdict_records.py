from sqlalchemy import select

from whitechapel.core.population import Population
from whitechapel.train.league.models import PoolVerdict
from whitechapel.train.league.record_set import RecordSet
from whitechapel.train.matches.comparison import Comparison
from whitechapel.train.win_record import WinRecord


class PoolVerdictRecords(RecordSet):
    """Each generation's verdict per population: its new main against the best
    earlier main on the fixed pool (train/league/pool_judge.py)."""

    def of(self, generation: int, population: Population) -> PoolVerdict | None:
        query = select(PoolVerdict).where(
            PoolVerdict.generationId == generation, PoolVerdict.population == population.name
        )
        return self.session.scalars(query).first()

    def answer(self, generation: int, population: Population) -> Comparison | None:
        """The generation's verdict for the population as the rule gave it; None until it is made."""
        verdict = self.of(generation, population)
        if verdict is None:
            return None
        candidate = _record(verdict.candidateWins, verdict.candidateGames)
        if verdict.result is None or candidate is None or verdict.noise is None:
            return None
        incumbent = _record(verdict.incumbentWins, verdict.incumbentGames)
        return Comparison(candidate, incumbent, verdict.noise, verdict.result, verdict.stopped or "")

    def all(self, population: Population) -> list[PoolVerdict]:
        """The population's verdicts, oldest first."""
        query = select(PoolVerdict).where(PoolVerdict.population == population.name)
        return list(self.session.scalars(query.order_by(PoolVerdict.generationId)))

    def start(self, generation: int, population: Population, candidateId: int, incumbentId: int | None) -> PoolVerdict:
        """The verdict to make, with its two players (no incumbent: the candidate alone)."""
        verdict = PoolVerdict(
            generationId=generation, population=population.name, candidateId=candidateId, incumbentId=incumbentId
        )
        self.session.add(verdict)
        self._commit()
        return verdict

    def finish(self, verdictId: int, answer: Comparison) -> PoolVerdict:
        """The verdict made: both records, the noise, the result and why it stopped."""
        verdict = self.session.get_one(PoolVerdict, verdictId)
        verdict.candidateWins, verdict.candidateGames = answer.candidate.wins, answer.candidate.games
        if answer.incumbent is not None:
            verdict.incumbentWins, verdict.incumbentGames = answer.incumbent.wins, answer.incumbent.games
        verdict.noise, verdict.result, verdict.stopped = answer.noise, answer.difference, answer.stopped
        self._commit()
        return verdict


def _record(wins: float | None, games: int | None) -> WinRecord | None:
    return WinRecord(wins, games) if wins is not None and games is not None else None
