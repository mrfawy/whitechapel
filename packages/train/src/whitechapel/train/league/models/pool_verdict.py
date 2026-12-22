from sqlalchemy import ForeignKey, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from whitechapel.train.league.models.base import Base
from whitechapel.train.matches.difference import Difference


class PoolVerdict(Base):
    """A generation's verdict for one population (doc/rl-review.md R6.4): its new
    main (the candidate) against the best earlier main (the incumbent: the
    highest worst case, the deployment pick's rule), both on the same games
    against the population's fixed pool, by the paired rule; in a generation
    with no earlier main, the candidate alone, by the precision rule. Its games
    are league matches. Started with its two players, so a resumed generation
    judges the same pair; finished with both records, the noise (two standard
    errors), the result and why it stopped."""

    __tablename__ = "pool_verdicts"
    __table_args__ = (UniqueConstraint("generationId", "population"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    generationId: Mapped[int] = mapped_column(ForeignKey("generations.id"))
    population: Mapped[str]  # its population's name
    candidateId: Mapped[int] = mapped_column(ForeignKey("players.id"))
    incumbentId: Mapped[int | None] = mapped_column(ForeignKey("players.id"))  # None: no earlier main
    candidateWins: Mapped[float | None]  # None until judged, as every field below
    candidateGames: Mapped[int | None]
    incumbentWins: Mapped[float | None]  # also None without an incumbent
    incumbentGames: Mapped[int | None]
    noise: Mapped[float | None]
    result: Mapped[Difference | None]
    stopped: Mapped[str | None]  # why: the signal was clear, level within the margin, precise enough, the cap
