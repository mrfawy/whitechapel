import logging
import shutil

from whitechapel.agents.checkpoint import Checkpoint
from whitechapel.agents.paths import checkpointPath, portable
from whitechapel.agents.spec import isCheckpoint
from whitechapel.core.game import Game
from whitechapel.core.population import Population, populationsOf
from whitechapel.train.imports import importName
from whitechapel.train.league.equilibrium import Equilibrium
from whitechapel.train.league.league_config import LeagueConfig
from whitechapel.train.league.learner_slot import LearnerSlot
from whitechapel.train.league.meta_game import MetaGame
from whitechapel.train.league.models import BestResponse, Player, PlayerKind, Role
from whitechapel.train.league.pruning import pruned
from whitechapel.train.league.registry import Registry
from whitechapel.train.policy_maker import PolicyMaker

log = logging.getLogger(__name__)


class Roster:
    """A league's players and the meta-game over them (doc/rl-review.md R6.3):
    each population's pool, added once; each population's base network; who
    joins and who is retired; and the table of results with its equilibrium."""

    def __init__(self, config: LeagueConfig, registry: Registry, game: Game, makePolicy: PolicyMaker):
        self.config, self.registry, self.game, self.makePolicy = config, registry, game, makePolicy

    # ---------- the pools ----------

    def addPools(self) -> None:
        """Each population's pool: scripted policies by name, and checkpoints,
        which the league copies. A player already there isn't added again, so an
        interrupted bootstrap adds only what's missing."""
        known = {(p.population, p.name) for p in self.registry.players.all(activeOnly=False)}
        for players in populationsOf(self.game):
            for spec in self.config.of(players).roles.pool:
                if isCheckpoint(spec):
                    self._importCheckpoint(players, spec, known)
                else:
                    self._addBot(players, spec, known)

    def _addBot(self, players: Population, name: str, known: set[tuple[str, str]]) -> None:
        for seat in players.seats:
            self.makePolicy(seat, name)  # a name nothing registered fails here, not in a match
        if (players.name, name) not in known:
            self.registry.players.add(players, PlayerKind.bot, name)

    def _importCheckpoint(self, players: Population, spec: str, known: set[tuple[str, str]]) -> None:
        path = checkpointPath(spec)
        plays = Checkpoint.load(path).population
        if plays != players.name:
            raise ValueError(f"{spec} is {plays}'s, not {players.name}'s: it can't be in the {players.name} pool")
        name = importName(path)
        if (players.name, name) not in known:
            copy = self.config.importsFolder / f"{name}.pt"  # the league keeps its own
            copy.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, copy)
            self.registry.players.add(players, PlayerKind.network, name, path=portable(copy))

    def base(self, players: Population) -> str:
        """The population's base network: the league's own copy (base/), made
        from the warm-up's the first time, so a resumed league needs no warm-up."""
        copy = self.config.basePath(players)
        if not copy.exists():
            copy.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(checkpointPath(self.config.base(players)), copy)
        return portable(copy)

    # ---------- the meta-game ----------

    def table(self) -> MetaGame:
        """The meta-game of the active players (every pair that plays each other
        must have played): the first population against its opponents."""
        first = populationsOf(self.game)[0]
        return MetaGame.of(
            self.registry.players.all(first),
            self.registry.players.all(first.opponents(self.game)),
            self.registry.matches.all(),
        )

    def solveAndStore(self) -> Equilibrium:
        """The equilibrium of the active players, stored as ratings and weights."""
        equilibrium = self.table().solve()
        self.registry.players.setEquilibrium(equilibrium)
        return equilibrium

    def startMix(self, generation: int) -> dict[int, float]:
        """The Nash mix the generation starts from (every population's, by player id):
        what its mains and league exploiters train against. Solved and recorded
        once, before anyone of this generation joins, so a resumed generation
        trains against the same mix."""
        mix = self.registry.generations.startMix(generation)
        if not mix:
            equilibrium = self.table().solve()
            mix = {playerId: w for weights in equilibrium.weights.values() for playerId, w in weights.items()}
            self.registry.generations.recordStartMix(generation, mix)
        return mix

    # ---------- joining and retiring ----------

    def response(self, slot: LearnerSlot) -> BestResponse:
        """The slot's run on record."""
        response = self.registry.generations.response(slot.generation, slot.population, slot.role)
        if response is None:
            raise ValueError(f"generation {slot.generation} has no {slot.population.name} {slot.role.value} run")
        return response

    def join(self, slot: LearnerSlot) -> None:
        """The slot's snapshot joins the population (once)."""
        response = self.response(slot)
        if response.championId is None:
            snapshot = self.registry.generations.addChampion(response)
            log.info(f"generation {slot.generation}: {slot.population.name} {slot.role.value} {snapshot.name} joins")

    def prune(self, players: Population, equilibrium: Equilibrium, generation: int) -> None:
        """Retire the networks `pruning.pruned` picks for the population: settled
        outside the equilibrium mix now and at the start of each of the last
        `pruneAfter` generations; never a bot, an import, the latest main or
        either exploiter's latest snapshot."""
        networks = [p for p in self.registry.players.all(players) if p.kind == PlayerKind.network]
        protected = self._protected(players, networks)
        ownEquilibrium = equilibrium.of(players)
        recent = [
            self.registry.generations.startMix(g) for g in range(generation, generation - self.config.pruneAfter, -1)
        ]
        for p in pruned(networks, protected, ownEquilibrium, recent, self.config.maxNetworks):
            self.registry.players.retire(p.id)
            rating, weight = ownEquilibrium.ratings[p.id], ownEquilibrium.weights[p.id]
            log.info(f"  pruned {p.name} (rating {rating:.0%}, weight {weight:.0%})")

    def _protected(self, players: Population, networks: list[Player]) -> set[int]:
        """The population's networks never pruned: the pool's checkpoints and each role's latest snapshot."""
        latest = (self.registry.players.latestChampion(players, role) for role in Role)
        poolNetworks = (p for p in networks if p.role is None)
        return {p.id for p in latest if p is not None} | {p.id for p in poolNetworks}
