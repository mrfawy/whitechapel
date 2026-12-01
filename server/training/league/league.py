import logging
from pathlib import Path

import torch

from rl.checkpoint import Checkpoint
from rl.episode import Episode
from rl.paths import checkpointPath, portable
from rl.policies import PolicyMix, make, names
from rl.side import Side
from training import paths, train
from training.league import matches
from training.league.equilibrium import Equilibrium
from training.league.league_config import LeagueConfig
from training.league.league_curves import LeagueCurves
from training.league.league_train_request import LeagueTrainRequest
from training.league.match_player import MatchPlayer
from training.league.meta_game import MetaGame
from training.league.mixes import MIN_WEIGHT, mainMix
from training.league.models import BestResponse, Generation, Player, PlayerKind, Role
from training.league.policy_maker import PolicyMaker
from training.league.pruning import pruned
from training.league.registry import Registry
from training.league.standings import standings
from training.train_config import TrainConfig
from training.trainer import Trainer

log = logging.getLogger(__name__)


class League:
    """The self-play league (doc/rl-review.md R6.3): a population, the meta-game
    over it (PSRO, Lanctot et al. 2017), and per side a main plus an exploiter
    (AlphaStar's league roles, Vinyals et al. 2019).

    The population: the scripted bots of both sides, any imported networks, and
    every main and exploiter snapshot. The table of match results between the two
    populations is the meta-game; its Nash equilibrium gives each side's mix and
    every player's rating (Nash averaging).

    Each generation:
      1. mains: per side, the main continues from its latest snapshot and trains
         against fixed shares of the other side's population (its Nash mix at
         the start of the generation, recorded; its main; its exploiter;
         everyone alike); both snapshots join
      2. exploiters: per side, the exploiter trains only against the other side's
         new main, continuing from its last snapshot or, once it has beaten the
         main often enough or for long enough, from scratch; both snapshots join
      3. every pair that hasn't met plays a match; prune each side towards
         `maxNetworks` networks (only those outside the Nash mix for
         `pruneAfter` generations, lowest rated first; never the bots, the
         latest main or the current exploiter); solve again
    A snapshot is the network at the end of its training run. Every step is
    recorded in the registry, so the league resumes after a crash.

    The registry is the caller's to open and close. The trainer, the match
    player and the policy maker are the real ones unless a test hands in others.
    """

    def __init__(
        self,
        config: LeagueConfig,
        registry: Registry,
        trainer: Trainer[LeagueTrainRequest] = train.run,
        playMatch: MatchPlayer = matches.play,
        makePolicy: PolicyMaker = make,
    ):
        self.config, self.registry = config, registry
        self.trainer, self.playMatch, self.makePolicy = trainer, playMatch, makePolicy

    def run(self, generations: int = 0):
        """Run `generations` generations (0: forever)."""
        self.bootstrap()
        with LeagueCurves(paths.TB_LOGS / f"league-{self.config.name}") as curves:
            done = 0
            while generations == 0 or done < generations:
                self.generation(curves)
                done += 1

    # ---------- bootstrap ----------

    def bootstrap(self):
        """Fill a new registry: the bots, the imported networks, and a match
        between every pair. Resumable: an interrupted bootstrap adds what's
        missing and plays only the pairs that haven't met."""
        if self.registry.flag("bootstrapped"):
            return
        known = {(p.side, p.name) for p in self.registry.players(activeOnly=False)}
        for side in Side:
            for name in names(side):
                if (side, name) not in known:
                    self.registry.addPlayer(side, PlayerKind.bot, name)
        for spec in self.config.imports:
            path = checkpointPath(spec)
            side = Checkpoint.load(path).side
            name = self._importName(path)
            if (side, name) not in known:
                self.registry.addPlayer(side, PlayerKind.network, name, path=portable(path))
        log.info("bootstrap: a match between every Jack and every police player")
        self._playMissing()
        self._solveAndStore()
        self.registry.setFlag("bootstrapped")
        log.info(standings(self.registry))

    @staticmethod
    def _importName(path: Path) -> str:
        """An imported checkpoint's name: its run folder (…/<run>/best.pt) or its file name."""
        return "import-" + (path.parent.name if path.stem in ("best", "last") else path.stem)

    # ---------- generations ----------

    def generation(self, curves: LeagueCurves):
        """One generation, from wherever an interrupted one stopped; its curves to `curves`."""
        generation = self.registry.openGeneration()
        # The mains' snapshots join only once both mains are trained, so while a
        # main is left to train the table is the one the generation started with
        # (even after a crash).
        startMix: dict[int, float] | None = None
        for side in Side:
            if not self._trained(generation, side, Role.main):
                if startMix is None:
                    startMix = self._startMix(generation)
                self._trainMain(generation, side, startMix)
        self._join(generation, Role.main)
        if self.config.exploiters:
            for side in Side:
                if not self._trained(generation, side, Role.exploiter):
                    self._trainExploiter(generation, side)
            self._join(generation, Role.exploiter)
        self._playMissing()
        for side in Side:
            self._prune(side, self._solveAndStore(), generation)
        equilibrium = self._solveAndStore()
        self.registry.finishGeneration(generation.id, equilibrium.value)
        log.info(f"generation {generation.id} done: Jack's equilibrium win rate {equilibrium.value:.0%}")
        log.info(standings(self.registry))
        curves.record(self.registry, generation.id, equilibrium, self._table(), self.config.exploiters)

    def _trained(self, generation: Generation, side: Side, role: Role) -> bool:
        response = self.registry.response(generation.id, side, role)
        return response is not None and response.run is not None

    def _join(self, generation: Generation, role: Role):
        """Both sides' snapshots in this role join the population (once)."""
        for side in Side:
            response = self._response(generation, side, role)
            if response.championId is None:
                snapshot = self.registry.addChampion(response)
                log.info(f"generation {generation.id}: {side.value} {role.value} {snapshot.name} joins")

    def _startMix(self, generation: Generation) -> dict[int, float]:
        """The Nash mix the generation starts from (both sides, by player id):
        what its mains train against. Solved and recorded once, before anyone of
        this generation joins, so a resumed generation trains against the same mix."""
        mix = self.registry.startMix(generation.id)
        if not mix:
            equilibrium = self._equilibrium()
            mix = {**equilibrium.weights[Side.jack], **equilibrium.weights[Side.police]}
            self.registry.recordStartMix(generation.id, mix)
        return mix

    def _trainMain(self, generation: Generation, side: Side, nash: dict[int, float]):
        """The side's main, against fixed shares of the other side's population."""
        parent = self.registry.latestChampion(side, Role.main)
        startCheckpoint = self.config.startCheckpoint(side)
        if parent is not None:
            init = self._pathOf(parent)
        elif startCheckpoint is not None:
            init = portable(checkpointPath(startCheckpoint))
        else:
            init = self._plainPath(side)
        opponents = self.registry.players(side.opponent)
        weights = mainMix(
            opponents,
            nash,
            self.registry.latestChampion(side.opponent, Role.main),
            self.registry.latestChampion(side.opponent, Role.exploiter),
            self.config,
        )
        self._train(generation, side, Role.main, parent, init, opponents, weights, "league-mix")

    def _trainExploiter(self, generation: Generation, side: Side):
        """The side's exploiter, only against the other side's current main."""
        runs = self.registry.exploiterRuns(side)
        restart = not runs or len(runs) >= self.config.exploiterSpan or self._reachedTarget(runs[-1])
        parent = None if restart else self.registry.player(self._championId(runs[-1]))
        init = self._plainPath(side) if parent is None else self._pathOf(parent)
        target = self.registry.latestChampion(side.opponent, Role.main)
        if target is None:
            raise ValueError(f"an exploiter trains against the {side.opponent.value} main, and there is none yet")
        self._train(generation, side, Role.exploiter, parent, init, [target], {target.id: 1.0}, "main")

    def _reachedTarget(self, run: BestResponse) -> bool:
        """Whether an exploiter's run ended beating the main often enough."""
        return run.lastRate is not None and run.lastRate >= self.config.exploiterTarget

    def _train(
        self,
        generation: Generation,
        side: Side,
        role: Role,
        parent: Player | None,
        init: str,
        opponents: list[Player],
        weights: dict[int, float],
        against: str,
    ):
        """One training run: `side` in `role` against `opponents`, one drawn per game by weight."""
        members = [o for o in opponents if weights[o.id] > MIN_WEIGHT]
        mix = PolicyMix([self.makePolicy(side.opponent, o.spec) for o in members], [weights[o.id] for o in members])
        response = self.registry.startResponse(generation.id, side, role, parent.id if parent else None, init)
        log.info(
            f"generation {generation.id}: {side.value} {role.value} from {parent.name if parent else init} "
            f"against " + ", ".join(f"{o.name} {weights[o.id]:.0%}" for o in members)
        )
        prefix = f"league-{self.config.name}-g{generation.id}" + ("-exploiter" if role == Role.exploiter else "")
        config = self._trainConfig(side, role, init, against, generation.id)
        result = self.trainer(
            LeagueTrainRequest(config=config, opponent=mix, runPrefix=prefix, generation=generation.id, role=role)
        )
        # the snapshot is the network at the end of the run: the run's "best"
        # checkpoint can be its untrained start (the first evaluation), and the
        # best of several noisy evaluations favours a lucky one
        self.registry.finishResponse(response.id, result.run, portable(result.last), result.lastRate, result.randomRate)
        log.info(
            f"generation {generation.id}: {side.value} {role.value} {result.run}: "
            f"{result.lastRate:.0%} against its opponents at the end (best {result.bestRate:.0%}, "
            f"random {result.randomRate:.0%})"
        )

    def _trainConfig(self, side: Side, role: Role, init: str, against: str, generation: int) -> TrainConfig:
        """A league run: whole games, the whole budget, from `init`."""
        c = self.config
        seed = c.seed + 4 * generation + (0 if side == Side.jack else 1) + (0 if role == Role.main else 2)
        return TrainConfig(
            side=side,
            opponentLabel=against,
            episode=Episode.game,
            fullBudget=True,
            decisions=c.budget,
            epoch=min(c.epoch, c.budget),
            envs=c.envs,
            evalEpisodes=c.trainEval,
            seed=seed,
            init=init,
        )

    def _plainPath(self, side: Side) -> str:
        """A network of the league's spec with random weights, saved once as a
        checkpoint: where a main starts without a start checkpoint and where an
        exploiter starts from scratch."""
        path = self.config.folder / f"plain-{side.value}.pt"
        if not path.exists():
            torch.manual_seed(self.config.seed + (0 if side == Side.jack else 1))
            Checkpoint.new(side, self.config.network, {"run": f"plain-{side.value}", "win_rate": 0.0}).save(path)
        return portable(path)

    # ---------- matches, equilibrium, pruning ----------

    def _playMissing(self):
        """A match for every active pair that hasn't met; each is recorded as soon
        as it's played, so an interrupted round plays only what's left."""
        for jack in self.registry.players(Side.jack):
            for police in self.registry.players(Side.police):
                if self.registry.hasMatch(jack.id, police.id):
                    continue
                seed = matches.matchSeed(jack.id, police.id)
                jackPolicy = self.makePolicy(Side.jack, jack.spec)
                res = self.playMatch(jackPolicy, self.makePolicy(Side.police, police.spec), self.config.evalGames, seed)
                self.registry.addMatch(jack.id, police.id, res.games, res.jackWins, res.arrests, seed)
                log.info(f"  {jack.name} vs {police.name}: Jack won {res.jackWins}/{res.games}, {res.arrests} arrested")

    def _table(self) -> MetaGame:
        """The meta-game of the active population (every pair must have played)."""
        return MetaGame.of(
            self.registry.players(Side.jack), self.registry.players(Side.police), self.registry.matches()
        )

    def _equilibrium(self) -> Equilibrium:
        """The equilibrium of the active population."""
        return self._table().solve()

    def _solveAndStore(self) -> Equilibrium:
        """The equilibrium of the active population, stored as ratings and weights."""
        equilibrium = self._equilibrium()
        self.registry.setEquilibrium(equilibrium)
        return equilibrium

    def _prune(self, side: Side, equilibrium: Equilibrium, generation: Generation):
        """Retire the networks `pruning.pruned` picks for the side: settled
        outside the equilibrium mix now and at the start of each of the last
        `pruneAfter` generations; never a bot, the latest main or the current
        exploiter."""
        networks = [p for p in self.registry.players(side) if p.kind == PlayerKind.network]
        protected = {
            p.id
            for p in (self.registry.latestChampion(side, Role.main), self.registry.latestChampion(side, Role.exploiter))
            if p is not None
        }
        weights, ratings = equilibrium.weights[side], equilibrium.ratings[side]
        recent = [self.registry.startMix(g) for g in range(generation.id, generation.id - self.config.pruneAfter, -1)]
        for p in pruned(networks, protected, weights, ratings, recent, self.config.maxNetworks):
            self.registry.retire(p.id)
            log.info(f"  pruned {p.name} (rating {ratings[p.id]:.0%}, weight {weights[p.id]:.0%})")

    # ---------- helpers ----------

    def _response(self, generation: Generation, side: Side, role: Role) -> BestResponse:
        response = self.registry.response(generation.id, side, role)
        if response is None:
            raise ValueError(f"generation {generation.id} has no {side.value} {role.value} run")
        return response

    @staticmethod
    def _pathOf(player: Player) -> str:
        if player.path is None:
            raise ValueError(f"{player.name} has no checkpoint")
        return player.path

    @staticmethod
    def _championId(run: BestResponse) -> int:
        if run.championId is None:
            raise ValueError(f"run {run.run} hasn't joined the population")
        return run.championId
