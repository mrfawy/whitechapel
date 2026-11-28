from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from sqlalchemy import create_engine, func, select, update
from sqlalchemy.orm import Session

from rl.side import Side
from training.league.models import Base, Flag, Generation, Match, Player, PlayerKind


class Registry:
    """The league's records in one sqlite file: players, matches, generations.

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

    def addPlayer(self, side: Side, kind: PlayerKind, name: str, rating: float,
                  path: Optional[str] = None, parent: Optional[int] = None) -> Player:
        player = Player(side=Side(side), kind=PlayerKind(kind), name=name, rating=rating,
                        path=path, parentId=parent)
        self.session.add(player)
        self._commit()
        return player

    def player(self, id: int) -> Player:
        return self.session.get(Player, id)

    def players(self, side: Optional[Side] = None, activeOnly: bool = True) -> List[Player]:
        query = select(Player).order_by(Player.id)
        if side is not None:
            query = query.where(Player.side == Side(side))
        if activeOnly:
            query = query.where(Player.active)
        return list(self.session.scalars(query))

    def best(self, side: Side, kind: PlayerKind = PlayerKind.network) -> Optional[Player]:
        """The side's highest-rated active player of that kind; the older one on a tie."""
        query = (select(Player)
                 .where(Player.side == Side(side), Player.kind == PlayerKind(kind), Player.active)
                 .order_by(Player.rating.desc(), Player.id)
                 .limit(1))
        return self.session.scalars(query).first()

    def setRating(self, id: int, rating: float, addGames: int = 0):
        player = self.player(id)
        player.rating = rating
        player.games += addGames
        self._commit()

    def retire(self, id: int):
        self.player(id).active = False
        self._commit()

    # ---------- matches ----------

    def addMatch(self, jack: int, police: int, games: int, jackWins: int, arrests: int, seed: int) -> Match:
        match = Match(jackId=jack, policeId=police, games=games, jackWins=jackWins, arrests=arrests, seed=seed)
        self.session.add(match)
        self._commit()
        return match

    def recordMatches(self, matches: Iterable[Match], ratings: Dict[int, float]):
        """Matches and the ratings they lead to, in one transaction: a crash
        before this changes nothing."""
        for match in matches:
            self.session.add(match)
            for id in (match.jackId, match.policeId):
                self.player(id).games += match.games
        for id, rating in ratings.items():
            self.player(id).rating = rating
        self._commit()

    def matches(self, after: int = 0) -> List[Match]:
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

    def startGeneration(self, side: Side, parent: int) -> int:
        generation = Generation(side=Side(side), parentId=parent)
        self.session.add(generation)
        self._commit()
        return generation.id

    def setCandidate(self, id: int, candidate: int):
        """Record the candidate as soon as it exists, so a crash can retire it."""
        self.session.get(Generation, id).candidateId = candidate
        self._commit()

    def finishGeneration(self, id: int, run: str, trainRate: float, randomRate: float,
                         candidate: Optional[int], accepted: bool):
        generation = self.session.get(Generation, id)
        generation.run, generation.trainRate, generation.randomRate = run, trainRate, randomRate
        generation.candidateId, generation.accepted = candidate, accepted
        generation.finished = datetime.now()
        self._commit()

    def abandonUnfinished(self) -> int:
        """Generations a crash interrupted: mark them finished and rejected, and
        retire their candidates (a half-rated network must not stay in the pool)."""
        unfinished = list(self.session.scalars(select(Generation).where(Generation.finished.is_(None))))
        candidates = [g.candidateId for g in unfinished if g.candidateId is not None]
        if candidates:
            self.session.execute(update(Player).where(Player.id.in_(candidates)).values(active=False))
        for generation in unfinished:
            generation.accepted, generation.finished = False, datetime.now()
        self._commit()
        self.session.expire_all()  # the bulk update bypassed the loaded players
        return len(unfinished)

    def generations(self) -> List[Generation]:
        return list(self.session.scalars(select(Generation).order_by(Generation.id)))

    def lastLearnerSide(self) -> Optional[Side]:
        """The side of the last completed generation (an interrupted one doesn't
        count, so that side gets its turn again)."""
        query = (select(Generation.side).where(Generation.run.is_not(None))
                 .order_by(Generation.id.desc()).limit(1))
        return self.session.scalar(query)

    # ---------- helpers ----------

    def _commit(self):
        """Commit, or undo everything since the last commit and re-raise (e.g. a
        duplicate player name), so the session stays usable."""
        try:
            self.session.commit()
        except Exception:
            self.session.rollback()
            raise
