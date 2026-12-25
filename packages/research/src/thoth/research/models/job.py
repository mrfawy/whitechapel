import json
from datetime import datetime
from typing import Any

from sqlalchemy.orm import Mapped, mapped_column

from thoth.research.models.base import Base
from thoth.research.models.job_kind import JobKind
from thoth.research.models.job_state import JobState


class Job(Base):
    """One job of a study: a run or league config (its table, as JSON: as
    written until it starts, then as it ran, overlaid by the study's
    constraints, whose fingerprint it records), with its label (a run's
    run-label, a league's name: its identity and its folder's name), its place
    on the board (waiting jobs are taken lowest first), its state, the jobs
    whose agents it names and so waits for, the recipe it started from
    (`parent`, a job's label) and what it changed (`change`), the git commit
    it was added on (and whether the tree had changes), the decisions it
    declares (`cost`) and those it trained once it ended, and a failure's
    error."""

    __tablename__ = "jobs"

    id: Mapped[int] = mapped_column(primary_key=True)
    label: Mapped[str] = mapped_column(unique=True)
    kind: Mapped[JobKind]
    config: Mapped[str]  # its config's table, as JSON
    place: Mapped[int]
    state: Mapped[JobState] = mapped_column(default=JobState.waiting)
    waitsFor: Mapped[str] = mapped_column(default="[]")  # the labels of the jobs it names, as JSON
    parent: Mapped[str | None]
    change: Mapped[str | None]
    commit: Mapped[str]
    dirty: Mapped[bool]
    cost: Mapped[int]
    constraints: Mapped[str | None]  # the fingerprint of the constraints it started under
    decisions: Mapped[int | None]
    error: Mapped[str | None]
    runner: Mapped[str | None]  # host:pid of the runner that claimed it
    added: Mapped[datetime] = mapped_column(default=datetime.now)
    started: Mapped[datetime | None]
    finished: Mapped[datetime | None]

    @property
    def table(self) -> dict[str, Any]:
        """Its config, as its file's table."""
        return json.loads(self.config)

    @property
    def waitingFor(self) -> list[str]:
        """The labels of the jobs it waits for."""
        return json.loads(self.waitsFor)

    @property
    def commitText(self) -> str:
        """Its commit, short, marked when the tree had changes."""
        return self.commit[:8] + ("+" if self.dirty else "")
