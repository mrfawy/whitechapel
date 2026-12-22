from sqlalchemy import select

from whitechapel.core.population import Population
from whitechapel.train.league.equilibrium import Equilibrium
from whitechapel.train.league.models import BestResponse, Player, PlayerKind, Role
from whitechapel.train.league.record_set import RecordSet


class PlayerRecords(RecordSet):
    """The league's players, of every population: their ratings and weights, who is retired."""

    def add(self, population: Population, kind: PlayerKind, name: str, path: str | None = None) -> Player:
        """A pool player: a bot by name, or an imported checkpoint (its path).
        A run's snapshot joins through GenerationRecords.addChampion."""
        player = Player(population=population.name, kind=PlayerKind(kind), name=name, path=path)
        self.session.add(player)
        self._commit()
        return player

    def player(self, playerId: int) -> Player:
        return self.session.get_one(Player, playerId)

    def all(self, population: Population | None = None, *, activeOnly: bool = True) -> list[Player]:
        """The players (of one population, or all), the retired too unless `activeOnly`."""
        query = select(Player).order_by(Player.id)
        if population is not None:
            query = query.where(Player.population == population.name)
        if activeOnly:
            query = query.where(Player.active)
        return list(self.session.scalars(query))

    def latestChampion(self, population: Population, role: Role = Role.main) -> Player | None:
        """The population's champion in that role from the most recent generation that has one."""
        query = (
            select(Player)
            .join(BestResponse, BestResponse.championId == Player.id)
            .where(BestResponse.population == population.name, BestResponse.role == Role(role))
            .order_by(BestResponse.generationId.desc())
            .limit(1)
        )
        return self.session.scalars(query).first()

    def setEquilibrium(self, equilibrium: Equilibrium) -> None:
        """Every active player's rating and weight, in one transaction."""
        for population, weights in equilibrium.weights.items():
            for playerId, weight in weights.items():
                player = self.player(playerId)
                player.weight, player.rating = weight, equilibrium.ratings[population][playerId]
        self._commit()

    def retire(self, playerId: int) -> None:
        self.player(playerId).active = False
        self._commit()
