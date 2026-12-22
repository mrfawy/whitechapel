from datetime import datetime

from sqlalchemy import ForeignKey, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from whitechapel.train.league.models.base import Base
from whitechapel.train.league.models.role import Role
from whitechapel.train.matches.difference import Difference


class BestResponse(Base):
    """One training run in a generation, for one population and role: where it
    started, its opponents (`RunOpponent`), the run, its verdict, and the
    snapshot it added to the league (an exploiter's run may add none: its
    `ExploiterVerdict` says). The verdict is its end network (`path`) against
    its start network (`init`) on the same games against its opponents, by the
    paired rule: each one's win rate, the noise of their difference (two
    standard errors) and the result."""

    __tablename__ = "best_responses"
    __table_args__ = (UniqueConstraint("generationId", "population", "role"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    generationId: Mapped[int] = mapped_column(ForeignKey("generations.id"))
    population: Mapped[str]  # its population's name
    role: Mapped[Role]
    # the snapshot it continued from; None: the base network, or an exploiter's run that didn't join (see init)
    parentId: Mapped[int | None] = mapped_column(ForeignKey("players.id"))
    init: Mapped[str]  # the checkpoint training started from
    run: Mapped[str | None]  # training run (TensorBoard name); None until it completes
    path: Mapped[str | None]  # the run's last checkpoint: the champion
    startRate: Mapped[float | None]  # None until the run is judged, as every field of its verdict
    endRate: Mapped[float | None]
    verdictGames: Mapped[int | None]  # games each
    noise: Mapped[float | None]
    result: Mapped[Difference | None]
    championId: Mapped[int | None] = mapped_column(ForeignKey("players.id"))  # set once it joined
    started: Mapped[datetime] = mapped_column(default=datetime.now)
    trained: Mapped[datetime | None]
