from pathlib import Path
from typing import Callable, Optional

import torch
from torch.utils.tensorboard import SummaryWriter

from rl import checkpoints
from rl.env import WhitechapelEnv
from rl.networks import build
from rl.policies import PolicyMix, checkpointPath, make, names
from rl.side import Side
from training import train
from training.league import matches
from training.league.equilibrium import Equilibrium
from training.league.league_config import LeagueConfig
from training.league.meta_game import MetaGame
from training.league.models import BestResponse, Generation, Player, PlayerKind
from training.league.paths import portable
from training.league.registry import Registry
from training.league.standings import standings

MIN_WEIGHT = 1e-6  # below this, a player isn't part of an equilibrium mix


class League:
    """The self-play league: Policy Space Response Oracles (PSRO, Lanctot et al.
    2017) with a Nash meta-solver (doc/rl-review.md R6.3).

    The population: the scripted bots of both sides, any imported networks, and
    one champion per side from every generation. The table of match results
    between the two populations is the meta-game; its Nash equilibrium gives each
    side's mix and every player's rating.

    Each generation:
      1. solve the meta-game: each side's equilibrium mix
      2. per side, train a best response against the other side's mix, starting
         from the side's latest champion (the plain network at first), for the
         whole budget; the network at the end of the run is the champion
      3. both champions join the population and play every opponent
      4. solve again: new ratings and weights; prune each side to `maxNetworks`
         networks (those outside the mix and lowest rated first; never the bots
         or the latest champion)
    Every step is recorded in the registry, so the league resumes after a crash.
    """

    def __init__(self, config: LeagueConfig, trainer: Callable = train.run, log: Callable = print):
        self.config = config
        self.trainer = trainer  # injectable for tests
        self.log = log
        self.registry = Registry(config.dir / "league.sqlite")
        self.writer: Optional[SummaryWriter] = None

    def run(self, generations: int = 0):
        """Run `generations` generations (0: forever)."""
        self.bootstrap()
        self.writer = SummaryWriter(str(train.TB_LOGS / f"league-{self.config.name}"))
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
            side = Side(torch.load(path, map_location="cpu")["side"])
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
        # The champions join only once both sides are trained, so while a side is
        # left to train the table is the one the generation started with (even
        # after a crash); once they've joined, it may be incomplete until the
        # missing matches are played, and it isn't needed.
        start: Optional[Equilibrium] = None
        for side in Side:
            response = self.registry.response(generation.id, side)
            if response is None or response.run is None:
                start = start or self._equilibrium()
                self._train(generation, side, start)
        for side in Side:
            response = self.registry.response(generation.id, side)
            if response.championId is None:
                champion = self.registry.addChampion(response)
                self.log(f"generation {generation.id}: {side.value} champion {champion.name} joins")
        self._playMissing()
        for side in Side:
            self._prune(side, self._solve())
        equilibrium = self._solve()
        self.registry.finishGeneration(generation.id, equilibrium.value)
        self.log(f"generation {generation.id} done: Jack's equilibrium win rate {equilibrium.value:.0%}")
        self.log(standings(self.registry))
        self._record(generation, equilibrium)

    def _train(self, generation: Generation, side: Side, equilibrium: Equilibrium):
        """A best response for `side` against the other side's equilibrium mix."""
        parent = self.registry.latestChampion(side)
        init = parent.path if parent else portable(self._plainNetwork(side))
        weights = equilibrium.weights[side.opponent]
        opponents = [o for o in self.registry.players(side.opponent) if weights[o.id] > MIN_WEIGHT]
        mix = PolicyMix([make(side.opponent, o.spec) for o in opponents], [weights[o.id] for o in opponents])
        response = self.registry.startResponse(generation.id, side, parent.id if parent else None, init)
        self.log(f"generation {generation.id}: {side.value} from {parent.name if parent else 'plain'} against "
                 + ", ".join(f"{o.name} {weights[o.id]:.0%}" for o in opponents))
        result = self.trainer(self._trainArgs(side, init, generation.id), mix,
                              runPrefix=f"league-{self.config.name}-g{generation.id}")
        # the champion is the network at the end of the run: the run's "best"
        # checkpoint can be its untrained start (the first evaluation), and the
        # best of several noisy evaluations favours a lucky one
        self.registry.finishResponse(response.id, result.run, portable(result.last), result.lastRate, result.randomRate)
        self.log(f"generation {generation.id}: {side.value} best response {result.run}: "
                 f"{result.lastRate:.0%} against the mix at the end (best {result.bestRate:.0%}, "
                 f"random {result.randomRate:.0%})")

    def _trainArgs(self, side: Side, init: str, generation: int):
        c = self.config
        return train.parseArgs([
            "--side", side.value, "--opponent", "league-mix", "--episode", "game",
            "--decisions", str(c.budget), "--epoch", str(min(c.epoch, c.budget)), "--envs", str(c.envs),
            "--eval-episodes", str(c.trainEval), "--full-budget",
            "--init", init, "--seed", str(c.seed + 2 * generation + (0 if side == Side.jack else 1)),
        ])

    def _plainNetwork(self, side: Side) -> Path:
        """A GNN with random weights, saved as a checkpoint: the first starting point."""
        path = self.config.dir / f"plain-{side.value}.pt"
        if path.exists():
            return path
        torch.manual_seed(self.config.seed + (0 if side == Side.jack else 1))
        env = WhitechapelEnv()
        actor, critic = build("gnn", side, env.observation_space(side), env.action_space(side).n,
                              self.config.hidden, self.config.layers)
        checkpoints.save(path, side, actor, critic, "gnn", self.config.hidden, self.config.layers,
                         {"run": f"plain-{side.value}", "win_rate": 0.0})
        return path

    # ---------- matches, equilibrium, pruning, records ----------

    def _playMissing(self):
        """A match for every active pair that hasn't met; each is recorded as soon
        as it's played, so an interrupted round plays only what's left."""
        for jack in self.registry.players(Side.jack):
            for police in self.registry.players(Side.police):
                if self.registry.hasMatch(jack.id, police.id):
                    continue
                seed = 100_000 + 1_000 * jack.id + police.id  # the same pairing always gets the same games
                res = matches.play(make(Side.jack, jack.spec), make(Side.police, police.spec),
                                   self.config.evalGames, seed)
                self.registry.addMatch(jack.id, police.id, res.games, res.jackWins, res.arrests, seed)
                self.log(f"  {jack.name} vs {police.name}: Jack won {res.jackWins}/{res.games}, "
                         f"{res.arrests} arrested")

    def _equilibrium(self) -> Equilibrium:
        """The equilibrium of the active population (every pair must have played)."""
        return MetaGame.of(self.registry.players(Side.jack), self.registry.players(Side.police),
                           self.registry.matches()).solve()

    def _solve(self) -> Equilibrium:
        """The equilibrium of the active population, stored as ratings and weights."""
        equilibrium = self._equilibrium()
        self.registry.setEquilibrium(equilibrium)
        return equilibrium

    def _prune(self, side: Side, equilibrium: Equilibrium):
        """Keep at most maxNetworks networks: those outside the equilibrium mix go
        first, lowest rated first; never a bot or the latest champion."""
        networks = [p for p in self.registry.players(side) if p.kind == PlayerKind.network]
        latest = self.registry.latestChampion(side)
        others = [p for p in networks if latest is None or p.id != latest.id]
        weights, ratings = equilibrium.weights[side], equilibrium.ratings[side]
        others.sort(key=lambda p: (weights[p.id] > MIN_WEIGHT, ratings[p.id], p.id))
        for p in others[: max(0, len(networks) - self.config.maxNetworks)]:
            self.registry.retire(p.id)
            self.log(f"  pruned {p.name} (rating {ratings[p.id]:.0%}, weight {weights[p.id]:.0%})")

    def _record(self, generation: Generation, equilibrium: Equilibrium):
        """The league's TensorBoard curves (league-<name>)."""
        g, w = generation.id, self.writer
        w.add_scalar("league/value", equilibrium.value, g)
        table = MetaGame.of(self.registry.players(Side.jack), self.registry.players(Side.police),
                            self.registry.matches())
        for side in Side:
            members = self.registry.players(side)
            w.add_scalar(f"league/{side.value}_population", len(members), g)
            w.add_scalar(f"league/{side.value}_support",
                         sum(1 for p in members if equilibrium.weights[side][p.id] > MIN_WEIGHT), g)
            response: BestResponse = self.registry.response(g, side)
            w.add_scalar(f"league/{side.value}_train_rate", response.trainRate, g)
            w.add_scalar(f"league/{side.value}_random_rate", response.randomRate, g)
            champion = self.registry.player(response.championId)
            if champion.active:
                w.add_scalar(f"league/{side.value}_champion_rating", equilibrium.ratings[side][champion.id], g)
                self._yardstick(table, side, champion, g)
            for p in members:
                if p.kind == PlayerKind.bot:
                    w.add_scalar(f"bots/{side.value}_{p.name}_rating", equilibrium.ratings[side][p.id], g)
        w.flush()

    def _yardstick(self, table: MetaGame, side: Side, champion: Player, g: int):
        """The champion's win rate against each scripted bot of the other side:
        comparable across generations, whatever the population holds."""
        if side == Side.jack:
            j = table.jacks.index(champion)
            for p, police in enumerate(table.police):
                if police.kind == PlayerKind.bot:
                    self.writer.add_scalar(f"yardstick/jack_vs_{police.name}", table.wins[j, p], g)
        else:
            p = table.police.index(champion)
            for j, jack in enumerate(table.jacks):
                if jack.kind == PlayerKind.bot:
                    self.writer.add_scalar(f"yardstick/police_vs_{jack.name}", 1.0 - table.wins[j, p], g)
