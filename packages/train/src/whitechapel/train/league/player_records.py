from sqlalchemy import select

from whitechapel.core.side import Side
from whitechapel.train.league.equilibrium import Equilibrium
from whitechapel.train.league.models import BestResponse, Player, PlayerKind, Role
from whitechapel.train.league.record_set import RecordSet


class PlayerRecords(RecordSet):
    """The league's population: its players, their ratings and weights, who is retired."""

    def add(self, side: Side, kind: PlayerKind, name: str, path: str | None = None) -> Player:
        """A pool player: a bot by name, or an imported checkpoint (its path).
        A run's snapshot joins through GenerationRecords.addChampion."""
        player = Player(side=side.value, kind=PlayerKind(kind), name=name, path=path)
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

    def setEquilibrium(self, equilibrium: Equilibrium) -> None:
        """Every active player's rating and weight, in one transaction."""
        for side, weights in equilibrium.weights.items():
            for playerId, weight in weights.items():
                player = self.player(playerId)
                player.weight, player.rating = weight, equilibrium.ratings[side][playerId]
        self._commit()

    def retire(self, playerId: int) -> None:
        self.player(playerId).active = False
        self._commit()
