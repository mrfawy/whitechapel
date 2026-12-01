from datetime import datetime
from pathlib import Path

from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import Session

from rl.side import Side
from training.league.equilibrium import Equilibrium
from training.league.models import Base, BestResponse, Flag, Generation, Match, Player, PlayerKind, Role, StartMix


class Registry:
    """The league's records in one sqlite file: players, matches, generations
    and their best responses.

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

    # ---------- players ----------

    def addPlayer(
        self,
        side: Side,
        kind: PlayerKind,
        name: str,
        path: str | None = None,
        parent: int | None = None,
        generation: int | None = None,
    ) -> Player:
        player = Player(
            side=Side(side), kind=PlayerKind(kind), name=name, path=path, parentId=parent, generation=generation
        )
        self.session.add(player)
        self._commit()
        return player

    def player(self, id: int) -> Player:
        return self.session.get(Player, id)

    def players(self, side: Side | None = None, activeOnly: bool = True) -> list[Player]:
        query = select(Player).order_by(Player.id)
        if side is not None:
            query = query.where(Player.side == Side(side))
        if activeOnly:
            query = query.where(Player.active)
        return list(self.session.scalars(query))

    def best(self, side: Side, kind: PlayerKind | None = PlayerKind.network) -> Player | None:
        """The side's highest-rated active player (of that kind; None: any); the older one on a tie."""
        query = select(Player).where(Player.side == Side(side), Player.active)
        if kind is not None:
            query = query.where(Player.kind == PlayerKind(kind))
        return self.session.scalars(query.order_by(Player.rating.desc(), Player.id).limit(1)).first()

    def latestChampion(self, side: Side, role: Role = Role.main) -> Player | None:
        """The side's champion in that role from the most recent generation that has one."""
        query = (
            select(Player)
            .join(BestResponse, BestResponse.championId == Player.id)
            .where(BestResponse.side == Side(side), BestResponse.role == Role(role))
            .order_by(BestResponse.generationId.desc())
            .limit(1)
        )
        return self.session.scalars(query).first()

    def setEquilibrium(self, equilibrium: Equilibrium):
        """Every active player's rating and weight, in one transaction."""
        for side in Side:
            for id, weight in equilibrium.weights[side].items():
                player = self.player(id)
                player.weight, player.rating = weight, equilibrium.ratings[side][id]
        self._commit()

    def retire(self, id: int):
        self.player(id).active = False
        self._commit()

    # ---------- matches ----------

    def addMatch(self, jack: int, police: int, games: int, jackWins: int, arrests: int, seed: int) -> Match:
        """A match and the games it adds to both players, in one transaction."""
        match = Match(jackId=jack, policeId=police, games=games, jackWins=jackWins, arrests=arrests, seed=seed)
        self.session.add(match)
        for id in (jack, police):
            self.player(id).games += games
        self._commit()
        return match

    def matches(self, after: int = 0) -> list[Match]:
        return list(self.session.scalars(select(Match).where(Match.id > after).order_by(Match.id)))

    def matchCount(self) -> int:
        return self.session.scalar(select(func.count()).select_from(Match))

    def hasMatch(self, jack: int, police: int) -> bool:
        query = select(Match.id).where(Match.jackId == jack, Match.policeId == police).limit(1)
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

    def finishGeneration(self, id: int, value: float):
        generation = self.session.get(Generation, id)
        generation.value, generation.finished = value, datetime.now()
        self._commit()

    def generations(self, finishedOnly: bool = False) -> list[Generation]:
        query = select(Generation).order_by(Generation.id)
        if finishedOnly:
            query = query.where(Generation.finished.is_not(None))
        return list(self.session.scalars(query))

    def recordStartMix(self, generation: int, weights: dict[int, float]):
        """The Nash mix the generation starts from: every active player's weight, by id."""
        for id, weight in weights.items():
            self.session.merge(StartMix(generationId=generation, playerId=id, weight=weight))
        self._commit()

    def startMix(self, generation: int) -> dict[int, float]:
        """The generation's start mix by player id (empty if none was recorded)."""
        query = select(StartMix).where(StartMix.generationId == generation)
        return {row.playerId: row.weight for row in self.session.scalars(query)}

    # ---------- best responses ----------

    def response(self, generation: int, side: Side, role: Role = Role.main) -> BestResponse | None:
        query = select(BestResponse).where(
            BestResponse.generationId == generation, BestResponse.side == Side(side), BestResponse.role == Role(role)
        )
        return self.session.scalars(query).first()

    def responses(self, side: Side | None = None, role: Role | None = None) -> list[BestResponse]:
        query = select(BestResponse).order_by(BestResponse.generationId, BestResponse.side, BestResponse.role)
        if side is not None:
            query = query.where(BestResponse.side == Side(side))
        if role is not None:
            query = query.where(BestResponse.role == Role(role))
        return list(self.session.scalars(query))

    def exploiterRuns(self, side: Side) -> list[BestResponse]:
        """The side's current exploiter: its finished runs since it last started
        from scratch (a run without a parent), oldest first."""
        runs = [r for r in self.responses(side, Role.exploiter) if r.championId is not None]
        restarts = [i for i, r in enumerate(runs) if r.parentId is None]
        return runs[restarts[-1] :] if restarts else []

    def startResponse(self, generation: int, side: Side, role: Role, parent: int | None, init: str) -> BestResponse:
        """A new training run for this generation, side and role; an interrupted one starts over."""
        response = self.response(generation, side, role)
        if response is None:
            response = BestResponse(generationId=generation, side=Side(side), role=Role(role))
            self.session.add(response)
        response.parentId, response.init, response.started = parent, init, datetime.now()
        self._commit()
        return response

    def finishResponse(self, id: int, run: str, path: str, trainRate: float, randomRate: float):
        response = self.session.get(BestResponse, id)
        response.run, response.path = run, path
        response.trainRate, response.randomRate, response.trained = trainRate, randomRate, datetime.now()
        self._commit()

    def addChampion(self, response: BestResponse) -> Player:
        """The run's best checkpoint joins the population, in one transaction with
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

    # ---------- helpers ----------

    def _commit(self):
        """Commit, or undo everything since the last commit and re-raise (e.g. a
        duplicate player name), so the session stays usable."""
        try:
            self.session.commit()
        except Exception:
            self.session.rollback()
            raise
