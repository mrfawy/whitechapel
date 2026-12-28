from collections.abc import Sequence
from pathlib import Path

from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import Session

from thoth.train import paths
from thoth.train.benchmark.benchmark import Benchmark
from thoth.train.benchmark.benchmark_version import BenchmarkVersion, Mixes
from thoth.train.benchmark.contestant import Contestant
from thoth.train.benchmark.entrant import Entrant
from thoth.train.benchmark.models import Base, Measurement, Member, MixWeight, PlayedMatch, Version
from thoth.train.benchmark.result_table import ResultTable
from thoth.train.estimate import Estimate
from thoth.train.win_record import WinRecord

DATABASE = "benchmark.sqlite"  # in a game's folder of benchmark records
FIRST = 0  # the first version's number: the anchors

Matches = Sequence[tuple[Contestant, WinRecord]]  # a player's matches: each opponent with the player's record


class BenchmarkStore:
    """A game's benchmark records in one sqlite file
    (training/benchmarks/<game>/benchmark.sqlite), written by the benchmark
    alone: its versions (0 its anchors, from its config, written when the
    file is made; one more with each promotion), each with the members it
    added and, once solved, each population's mix; every match it played;
    and every measurement of an agent against a version's mix. A context
    manager: `with BenchmarkStore(benchmark) as store:` closes it at the end.

    Every write is one transaction, so a crash leaves the file consistent and
    the benchmark resumes from it."""

    def __init__(self, benchmark: Benchmark):
        self.benchmark = benchmark
        path = self.path(benchmark.game)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.engine = create_engine(f"sqlite:///{path}")
        Base.metadata.create_all(self.engine)
        self.session = Session(self.engine, expire_on_commit=False)
        if self.session.get(Version, FIRST) is None:
            self._addVersion(
                FIRST, None, {side: tuple(map(Entrant, agents)) for side, agents in benchmark.anchors.items()}
            )

    @staticmethod
    def path(game: str) -> Path:
        return paths.BENCHMARK_RECORDS / game / DATABASE

    @staticmethod
    def latestVersion(game: str) -> int:
        """The latest version of the game's benchmark, read without making its
        store (none yet: 0, its anchors')."""
        path = BenchmarkStore.path(game)
        if not path.exists():
            return FIRST
        engine = create_engine(f"sqlite:///{path}")
        try:
            with Session(engine) as session:
                return session.scalar(select(func.max(Version.number))) or FIRST
        finally:
            engine.dispose()

    def close(self) -> None:
        self.session.close()
        self.engine.dispose()

    def __enter__(self) -> "BenchmarkStore":
        return self

    def __exit__(self, *exception) -> None:
        self.close()

    def versions(self) -> list[BenchmarkVersion]:
        """Every version, the first first."""
        return [self._version(version) for version in self.session.scalars(select(Version).order_by(Version.number))]

    def latest(self) -> BenchmarkVersion:
        """The version agents are measured against now."""
        number = self.session.scalar(select(func.max(Version.number)))
        return self._version(self.session.get_one(Version, number))

    def members(self) -> dict[str, tuple[str, ...]]:
        """Each population's members, by its side's value, in the order they joined."""
        members: dict[str, tuple[str, ...]] = dict.fromkeys(self.benchmark.anchors, ())
        for member in self.session.scalars(select(Member).order_by(Member.version, Member.id)):
            members[member.side] += (member.agent,)
        return members

    def table(self) -> ResultTable:
        """Every match played, by pair (a member against itself is even: not in the table)."""
        table = ResultTable()
        for match in self.session.scalars(select(PlayedMatch).order_by(PlayedMatch.id)):
            player, opponent = (
                Contestant(match.playerSide, match.player),
                Contestant(match.opponentSide, match.opponent),
            )
            if player != opponent:
                table = table.plus(player, opponent, WinRecord(match.wins, match.games))
        return table

    def addMatches(self, player: Contestant, matches: Matches) -> None:
        """The members' own matches of `player`, against its rival members."""
        self.session.add_all(_played(player, matches, None))
        self._commit()

    def measurement(self, side: str, agent: str, version: int) -> list[tuple[str, WinRecord]] | None:
        """The agent's matches as `side` against the version's mix (each
        opponent's name with the agent's record); None if it wasn't measured."""
        query = select(Measurement).where(
            Measurement.side == side, Measurement.agent == agent, Measurement.version == version
        )
        measurement = self.session.scalar(query)
        if measurement is None:
            return None
        matches = select(PlayedMatch).where(PlayedMatch.measurementId == measurement.id).order_by(PlayedMatch.id)
        return [(match.opponent, WinRecord(match.wins, match.games)) for match in self.session.scalars(matches)]

    def addMeasurement(self, side: str, player: Contestant, version: int, matches: Matches) -> None:
        """The player's measurement as `side` against the version's mix, with its matches."""
        measurement = Measurement(side=side, agent=player.agent, version=version)
        self.session.add(measurement)
        self.session.flush()
        self.session.add_all(_played(player, matches, measurement.id))
        self._commit()

    def lastMeasured(self, agent: str) -> int | None:
        """The latest version the agent was measured against (None: never)."""
        return self.session.scalar(select(func.max(Measurement.version)).where(Measurement.agent == agent))

    def solve(self, version: int, mixes: Mixes, value: float) -> None:
        """The version's mixes, fixed."""
        for side, weights in mixes.items():
            self.session.add_all(MixWeight(version=version, side=side, agent=a, weight=w) for a, w in weights.items())
        self.session.get_one(Version, version).value = value
        self._commit()

    def promote(self, source: str | None, added: dict[str, tuple[Entrant, ...]]) -> int:
        """A new version with the agents added to each population; its number."""
        number = self.latest().number + 1
        self._addVersion(number, source, added)
        return number

    def _addVersion(self, number: int, source: str | None, added: dict[str, tuple[Entrant, ...]]) -> None:
        self.session.add(Version(number=number, source=source))
        for side, entrants in added.items():
            self.session.add_all(_member(side, number, entrant) for entrant in entrants)
        self._commit()

    def _version(self, version: Version) -> BenchmarkVersion:
        members = self.session.scalars(select(Member).where(Member.version == version.number).order_by(Member.id))
        added: dict[str, tuple[Entrant, ...]] = dict.fromkeys(self.benchmark.anchors, ())
        for member in members:
            added[member.side] += (_entrant(member),)
        weights = self.session.scalars(
            select(MixWeight).where(MixWeight.version == version.number).order_by(MixWeight.id)
        )
        mixes: Mixes = {}
        for weight in weights:
            mixes.setdefault(weight.side, {})[weight.agent] = weight.weight
        return BenchmarkVersion(version.number, version.created, version.source, added, mixes, version.value)

    def _commit(self) -> None:
        """Commit, or undo everything since the last commit and re-raise (e.g. a
        member added twice), so the session stays usable."""
        try:
            self.session.commit()
        except Exception:
            self.session.rollback()
            raise


def _played(player: Contestant, matches: Matches, measurementId: int | None) -> list[PlayedMatch]:
    return [
        PlayedMatch(
            playerSide=player.side,
            player=player.agent,
            opponentSide=opponent.side,
            opponent=opponent.agent,
            wins=record.wins,
            games=record.games,
            measurementId=measurementId,
        )
        for opponent, record in matches
        if record.games
    ]


def _member(side: str, version: int, entrant: Entrant) -> Member:
    score = entrant.score
    return Member(
        side=side,
        agent=entrant.agent,
        version=version,
        score=score.value if score else None,
        variance=score.variance if score else None,
    )


def _entrant(member: Member) -> Entrant:
    if member.score is None or member.variance is None:
        return Entrant(member.agent)
    return Entrant(member.agent, Estimate(member.score, member.variance))
