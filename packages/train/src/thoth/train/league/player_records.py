from sqlalchemy import select

from thoth.core.side import Side
from thoth.train.league.models import BestResponse, Player, PlayerKind, Role
from thoth.train.league.record_set import RecordSet


class PlayerRecords(RecordSet):
    """The league's population: its players, who never leave it."""

    def add(self, side: Side, kind: PlayerKind, name: str, path: str | None = None) -> Player:
        """A pool player: a bot by name, or an imported checkpoint (its path).
        A run's snapshot joins through GenerationRecords.addChampion."""
        player = Player(side=side.value, kind=PlayerKind(kind), name=name, path=path)
        self.session.add(player)
        self._commit()
        return player

    def player(self, playerId: int) -> Player:
        return self.session.get_one(Player, playerId)

    def players(self, side: Side | None = None) -> list[Player]:
        """The side's players (every side's: None), in the order they joined."""
        query = select(Player).order_by(Player.id)
        if side is not None:
            query = query.where(Player.side == side.value)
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
