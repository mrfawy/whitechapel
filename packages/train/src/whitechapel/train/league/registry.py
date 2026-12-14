from datetime import datetime
from pathlib import Path

from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import Session

from whitechapel.core.side import Side
from whitechapel.train.league.equilibrium import Equilibrium
from whitechapel.train.league.models import (
    Base,
    BenchmarkMatch,
    BestResponse,
    ExploiterVerdict,
    Flag,
    Generation,
    Match,
    Player,
    PlayerKind,
    Role,
    StartMix,
)


class Registry:
    """The league's records in one sqlite file: players, matches, generations
    and their best responses. A context manager: `with Registry(path) as registry:`
    closes it at the end.

    Every write is one transaction (one commit), so a crash leaves the file
    consistent and the league resumes from it (doc/rl-review.md R6.3).
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.engine = create_engine(f"sqlite:///{self.path}")
        Base.metadata.create_all(self.engine)
        self.session = Session(self.engine, expire_on_commit=False)

    def close(self):
        self.session.close()
        self.engine.dispose()

    def __enter__(self) -> "Registry":
        return self

    def __exit__(self, *exception) -> None:
        self.close()

    # ---------- players ----------

    def addPlayer(
        self,
        side: Side,
        kind: PlayerKind,
        name: str,
        path: str | None = None,
        parent: int | None = None,
        generation: int | None = None,
        role: Role | None = None,
    ) -> Player:
        player = Player(
            side=side.value,
            kind=PlayerKind(kind),
            name=name,
            path=path,
            parentId=parent,
            generation=generation,
            role=role,
        )
        self.session.add(player)
        self._commit()
        return player

    def player(self, playerId: int) -> Player:
        return self.session.get_one(Player, playerId)

    def players(self, side: Side | None = None, *, activeOnly: bool = True) -> list[Player]:
        query = select(Player).order_by(Player.id)
        if side is not None:
            query = query.where(Player.side == side.value)
        if activeOnly:
            query = query.where(Player.active)
        return list(self.session.scalars(query))

    def latestChampion(self, side: Side, role: Role = Role.main) -> Player | None:
        """The side's champion in that role from the most recent generation that has one."""
        query = (
            select(Player)
            .join(BestResponse, BestResponse.championId == Player.id)
            .where(BestResponse.side == side.value, BestResponse.role == Role(role))
            .order_by(BestResponse.generationId.desc())
            .limit(1)
        )
        return self.session.scalars(query).first()

    def setEquilibrium(self, equilibrium: Equilibrium):
        """Every active player's rating and weight, in one transaction."""
        for side, weights in equilibrium.weights.items():
            for playerId, weight in weights.items():
                player = self.player(playerId)
                player.weight, player.rating = weight, equilibrium.ratings[side][playerId]
        self._commit()

    def retire(self, playerId: int):
        self.player(playerId).active = False
        self._commit()

    # ---------- matches ----------

    def addMatch(self, first: int, second: int, games: int, firstWins: int, metricHits: int, seed: int) -> Match:
        """A match (a first-side player against a second-side one) and the games
        it adds to both players, in one transaction."""
        match = Match(
            firstId=first, secondId=second, games=games, firstWins=firstWins, metricHits=metricHits, seed=seed
        )
        self.session.add(match)
        for playerId in (first, second):
            self.player(playerId).games += games
        self._commit()
        return match

    def addBenchmarkMatch(self, side: Side, name: str, opponent: int, games: int, wins: int, seed: int):
        """A match of the side's benchmark (its config's) against a player of the other side."""
        match = BenchmarkMatch(side=side.value, name=name, opponentId=opponent, games=games, wins=wins, seed=seed)
        self.session.add(match)
        self._commit()

    def latestBenchmark(self, side: Side) -> str | None:
        """The side's benchmark that played last (the config's now, once it has
        played); None if none has."""
        query = select(BenchmarkMatch.name).where(BenchmarkMatch.side == side.value)
        return self.session.scalar(query.order_by(BenchmarkMatch.id.desc()).limit(1))

    def benchmarkMatches(self, side: Side, name: str) -> list[BenchmarkMatch]:
        """The matches of the side's benchmark `name`, oldest first."""
        query = select(BenchmarkMatch).where(BenchmarkMatch.side == side.value, BenchmarkMatch.name == name)
        return list(self.session.scalars(query.order_by(BenchmarkMatch.id)))

    def matches(self) -> list[Match]:
        return list(self.session.scalars(select(Match).order_by(Match.id)))

    def matchCount(self) -> int:
        return self.session.scalar(select(func.count()).select_from(Match)) or 0

    def hasMatch(self, first: int, second: int) -> bool:
        query = select(Match.id).where(Match.firstId == first, Match.secondId == second).limit(1)
        return self.session.scalar(query) is not None

    # ---------- flags ----------

    def flag(self, key: str) -> bool:
        return self.session.get(Flag, key) is not None

    def setFlag(self, key: str):
        self.session.merge(Flag(key=key))
        self._commit()

    # ---------- generations ----------

    def openGeneration(self) -> Generation:
        """The unfinished generation (one a crash interrupted), or a new one."""
        query = select(Generation).where(Generation.finished.is_(None)).order_by(Generation.id).limit(1)
        generation = self.session.scalars(query).first()
        if generation is None:
            generation = Generation()
            self.session.add(generation)
            self._commit()
        return generation

    def finishGeneration(self, generationId: int, value: float):
        generation = self.session.get_one(Generation, generationId)
        generation.value, generation.finished = value, datetime.now()
        self._commit()

    def generations(self, *, finishedOnly: bool = False) -> list[Generation]:
        query = select(Generation).order_by(Generation.id)
        if finishedOnly:
            query = query.where(Generation.finished.is_not(None))
        return list(self.session.scalars(query))

    def recordStartMix(self, generation: int, weights: dict[int, float]):
        """The Nash mix the generation starts from: every active player's weight, by id."""
        for playerId, weight in weights.items():
            self.session.merge(StartMix(generationId=generation, playerId=playerId, weight=weight))
        self._commit()

    def startMix(self, generation: int) -> dict[int, float]:
        """The generation's start mix by player id (empty if none was recorded)."""
        query = select(StartMix).where(StartMix.generationId == generation)
        return {row.playerId: row.weight for row in self.session.scalars(query)}

    # ---------- best responses ----------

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

    def startResponse(self, generation: int, side: Side, role: Role, parent: int | None, init: str) -> BestResponse:
        """A new training run for this generation, side and role; an interrupted one starts over."""
        response = self.response(generation, side, role)
        if response is None:
            response = BestResponse(generationId=generation, side=side.value, role=Role(role))
            self.session.add(response)
        response.parentId, response.init, response.started = parent, init, datetime.now()
        self._commit()
        return response

    def finishResponse(self, responseId: int, run: str, path: str, lastRate: float, randomRate: float):
        response = self.session.get_one(BestResponse, responseId)
        response.run, response.path = run, path
        response.lastRate, response.randomRate, response.trained = lastRate, randomRate, datetime.now()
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

    def recordProbe(self, responseId: int, *, mixRate: float, probeRate: float, curriculum: bool):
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
    ):
        """Whether the run's snapshot joins and the learner resets (a main exploiter's with its check)."""
        verdict = self.verdict(responseId) or ExploiterVerdict(responseId=responseId)
        verdict.checkRate, verdict.exploited, verdict.joins, verdict.resets = checkRate, exploited, joins, resets
        self.session.add(verdict)
        self._commit()

    # ---------- helpers ----------

    def _commit(self):
        """Commit, or undo everything since the last commit and re-raise (e.g. a
        duplicate player name), so the session stays usable."""
        try:
            self.session.commit()
        except Exception:
            self.session.rollback()
            raise
