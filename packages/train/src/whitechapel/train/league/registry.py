from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from whitechapel.train.league.benchmark_records import BenchmarkRecords
from whitechapel.train.league.generation_records import GenerationRecords
from whitechapel.train.league.match_records import MatchRecords
from whitechapel.train.league.models import Base
from whitechapel.train.league.player_records import PlayerRecords
from whitechapel.train.league.pool_verdict_records import PoolVerdictRecords


class Registry:
    """The league's records in one sqlite file, as five record sets over one
    session: `players`, `matches`, `benchmarks` (the benchmarks' matches),
    `generations` (milestones, generations, runs and their verdicts) and
    `poolVerdicts` (each generation's verdict per population). A
    context manager: `with Registry(path) as registry:` closes it at the end.

    Every write is one transaction (one commit), so a crash leaves the file
    consistent and the league resumes from it (doc/rl-review.md R6.3).
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.engine = create_engine(f"sqlite:///{self.path}")
        Base.metadata.create_all(self.engine)
        self.session = Session(self.engine, expire_on_commit=False)
        self.players = PlayerRecords(self.session)
        self.matches = MatchRecords(self.session)
        self.benchmarks = BenchmarkRecords(self.session)
        self.generations = GenerationRecords(self.session)
        self.poolVerdicts = PoolVerdictRecords(self.session)

    def close(self) -> None:
        self.session.close()
        self.engine.dispose()

    def __enter__(self) -> "Registry":
        return self

    def __exit__(self, *exception) -> None:
        self.close()
