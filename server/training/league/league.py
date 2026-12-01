from collections.abc import Callable
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

from rl.checkpoint import Checkpoint
from rl.episode import Episode
from rl.paths import checkpointPath, portable
from rl.policies import PolicyMix, make, names
from rl.side import Side
from training import paths, train
from training.league import matches
from training.league.equilibrium import Equilibrium
from training.league.league_config import LeagueConfig
from training.league.league_train_request import LeagueTrainRequest
from training.league.meta_game import MetaGame
from training.league.mixes import mainMix
from training.league.models import Generation, Player, PlayerKind, Role
from training.league.registry import Registry
from training.league.standings import standings
from training.train_config import TrainConfig
from training.trainer import Trainer

MIN_WEIGHT = 1e-6  # below this, a player isn't part of a mix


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
    """

    def __init__(self, config: LeagueConfig, trainer: Trainer[LeagueTrainRequest] = train.run, log: Callable = print):
        self.config = config
        self.trainer = trainer  # injectable for tests
        self.log = log
        self.registry = Registry(paths.registryPath(config.dir))
        self.writer: SummaryWriter | None = None

    def run(self, generations: int = 0):
        """Run `generations` generations (0: forever)."""
        self.bootstrap()
        self.writer = SummaryWriter(str(paths.TB_LOGS / f"league-{self.config.name}"))
        try:
            done = 0
            while generations == 0 or done < generations:
                self.generation()
                done += 1
        finally:
            self.writer.close()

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
        self.log("bootstrap: a match between every Jack and every police player")
        self._playMissing()
        self._solve()
        self.registry.setFlag("bootstrapped")
        self.log(standings(self.registry))

    @staticmethod
    def _importName(path: Path) -> str:
        """An imported checkpoint's name: its run folder (…/<run>/best.pt) or its file name."""
        return "import-" + (path.parent.name if path.stem in ("best", "last") else path.stem)

    # ---------- generations ----------

    def generation(self):
        generation = self.registry.openGeneration()
        # The mains' snapshots join only once both mains are trained, so while a
        # main is left to train the table is the one the generation started with
        # (even after a crash).
        start: dict[int, float] | None = None
        for side in Side:
            if not self._trained(generation, side, Role.main):
                if start is None:
                    start = self._startMix(generation)
                self._trainMain(generation, side, start)
        self._join(generation, Role.main)
        if self.config.exploiters:
            for side in Side:
                if not self._trained(generation, side, Role.exploiter):
                    self._trainExploiter(generation, side)
            self._join(generation, Role.exploiter)
        self._playMissing()
        for side in Side:
            self._prune(side, self._solve(), generation)
        equilibrium = self._solve()
        self.registry.finishGeneration(generation.id, equilibrium.value)
        self.log(f"generation {generation.id} done: Jack's equilibrium win rate {equilibrium.value:.0%}")
        self.log(standings(self.registry))
        self._record(generation, equilibrium)

    def _trained(self, generation: Generation, side: Side, role: Role) -> bool:
        response = self.registry.response(generation.id, side, role)
        return response is not None and response.run is not None

    def _join(self, generation: Generation, role: Role):
        """Both sides' snapshots in this role join the population (once)."""
        for side in Side:
            response = self.registry.response(generation.id, side, role)
            if response.championId is None:
                snapshot = self.registry.addChampion(response)
                self.log(f"generation {generation.id}: {side.value} {role.value} {snapshot.name} joins")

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
        start = self.config.startJack if side == Side.jack else self.config.startPolice
        init = parent.path if parent else (portable(checkpointPath(start)) if start else self._plainPath(side))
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
        restart = (
            not runs or len(runs) >= self.config.exploiterSpan or runs[-1].trainRate >= self.config.exploiterTarget
        )
        parent = None if restart else self.registry.player(runs[-1].championId)
        init = self._plainPath(side) if restart else parent.path
        target = self.registry.latestChampion(side.opponent, Role.main)
        self._train(generation, side, Role.exploiter, parent, init, [target], {target.id: 1.0}, "main")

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
        mix = PolicyMix([make(side.opponent, o.spec) for o in members], [weights[o.id] for o in members])
        response = self.registry.startResponse(generation.id, side, role, parent.id if parent else None, init)
        self.log(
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
        self.log(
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
        checkpoint: where a main starts without `start…` and where an exploiter
        starts from scratch."""
        path = self.config.dir / f"plain-{side.value}.pt"
        if not path.exists():
            torch.manual_seed(self.config.seed + (0 if side == Side.jack else 1))
            Checkpoint.new(side, self.config.network, {"run": f"plain-{side.value}", "win_rate": 0.0}).save(path)
        return portable(path)

    # ---------- matches, equilibrium, pruning, records ----------

    def _playMissing(self):
        """A match for every active pair that hasn't met; each is recorded as soon
        as it's played, so an interrupted round plays only what's left."""
        for jack in self.registry.players(Side.jack):
            for police in self.registry.players(Side.police):
                if self.registry.hasMatch(jack.id, police.id):
                    continue
                # the same pairing always gets the same games. Note: pairs collide once a
                # police id passes 1000 (~250 generations); changing the formula would
                # change which games new pairs play (doc/refactor-plan.md, bugs)
                seed = 100_000 + 1_000 * jack.id + police.id
                res = matches.play(
                    make(Side.jack, jack.spec), make(Side.police, police.spec), self.config.evalGames, seed
                )
                self.registry.addMatch(jack.id, police.id, res.games, res.jackWins, res.arrests, seed)
                self.log(f"  {jack.name} vs {police.name}: Jack won {res.jackWins}/{res.games}, {res.arrests} arrested")

    def _table(self) -> MetaGame:
        """The meta-game of the active population (every pair must have played)."""
        return MetaGame.of(
            self.registry.players(Side.jack), self.registry.players(Side.police), self.registry.matches()
        )

    def _equilibrium(self) -> Equilibrium:
        return self._table().solve()

    def _solve(self) -> Equilibrium:
        """The equilibrium of the active population, stored as ratings and weights."""
        equilibrium = self._equilibrium()
        self.registry.setEquilibrium(equilibrium)
        return equilibrium

    def _prune(self, side: Side, equilibrium: Equilibrium, generation: Generation):
        """Bring the side towards maxNetworks networks, pruning only those that
        have settled outside the equilibrium mix: outside it now and at the start
        of each of the last `pruneAfter` generations (one solve of noisy matches
        can leave a useful player out once). Lowest rated go first; never a bot,
        the latest main or the current exploiter. While too few have settled
        out, the side keeps more than maxNetworks."""
        networks = [p for p in self.registry.players(side) if p.kind == PlayerKind.network]
        kept = {
            p.id
            for p in (self.registry.latestChampion(side, Role.main), self.registry.latestChampion(side, Role.exploiter))
            if p is not None
        }
        weights, ratings = equilibrium.weights[side], equilibrium.ratings[side]
        recent = [self.registry.startMix(g) for g in range(generation.id, generation.id - self.config.pruneAfter, -1)]

        def settledOut(p: Player) -> bool:  # no row: it wasn't in the population yet
            return weights[p.id] <= MIN_WEIGHT and all(mix.get(p.id, 1.0) <= MIN_WEIGHT for mix in recent)

        candidates = sorted(
            (p for p in networks if p.id not in kept and settledOut(p)), key=lambda p: (ratings[p.id], p.id)
        )
        for p in candidates[: max(0, len(networks) - self.config.maxNetworks)]:
            self.registry.retire(p.id)
            self.log(f"  pruned {p.name} (rating {ratings[p.id]:.0%}, weight {weights[p.id]:.0%})")

    def _record(self, generation: Generation, equilibrium: Equilibrium):
        """The league's TensorBoard curves (league-<name>)."""
        g, w = generation.id, self.writer
        table = self._table()
        # PSRO's exploitability estimate: how much each new main gains on the mix it trained against
        start = self.registry.startMix(g)
        gains = (
            {side: table.gain(self.registry.latestChampion(side, Role.main), start) for side in Side} if start else {}
        )
        w.add_scalar("league/value", equilibrium.value, g)
        for side in Side:
            members = self.registry.players(side)
            w.add_scalar(f"league/{side.value}_population", len(members), g)
            w.add_scalar(
                f"league/{side.value}_support",
                sum(1 for p in members if equilibrium.weights[side][p.id] > MIN_WEIGHT),
                g,
            )
            for p in members:
                if p.kind == PlayerKind.bot:
                    w.add_scalar(f"bots/{side.value}_{p.name}_rating", equilibrium.ratings[side][p.id], g)
            for role in Role if self.config.exploiters else [Role.main]:
                response = self.registry.response(g, side, role)
                w.add_scalar(f"train/{side.value}_{role.value}_rate", response.trainRate, g)
                w.add_scalar(f"train/{side.value}_{role.value}_random_rate", response.randomRate, g)
            main = self.registry.latestChampion(side, Role.main)
            w.add_scalar(f"main/{side.value}_rating", equilibrium.ratings[side][main.id], g)
            w.add_scalar(f"main/{side.value}_worst_case", table.worstCase(main), g)
            for opponent in table.police if side == Side.jack else table.jacks:
                if opponent.kind == PlayerKind.bot:  # the yardstick: comparable whatever the population holds
                    w.add_scalar(f"yardstick/{side.value}_vs_{opponent.name}", table.winRate(main, opponent), g)
            if gains:
                w.add_scalar(f"psro/{side.value}_main_gain", gains[side], g)
            if self.config.exploiters:
                exploiter = self.registry.latestChampion(side, Role.exploiter)
                target = self.registry.latestChampion(side.opponent, Role.main)
                # how far a learner trained only against the other side's main beats it
                w.add_scalar(f"exploit/{side.value}_exploiter_vs_main", table.winRate(exploiter, target), g)
        if gains:
            w.add_scalar("psro/nash_conv", sum(gains.values()), g)  # NashConv: both sides' gains
        w.flush()
