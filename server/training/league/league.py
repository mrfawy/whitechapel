"""The self-play league (doc/rl-review.md R6.3).

Bootstrap (empty registry): the scripted bots of both sides plus one `plain`
network per side (a GNN with random weights), rated by a round-robin.

Then, generation after generation, sides alternating:
  1. the learner starts from its side's best-rated network
  2. it trains (training/train.py) on whole games against a mix of the other
     side's pool, one opponent per game, drawn by prioritised fictitious
     self-play plus a uniform share of every player (nothing is forgotten)
  3. the candidate plays evaluation matches against every opponent; Elo ratings
     are updated from the real results
  4. it joins the pool if it out-rates its parent by `margin`, or beat the mix
     at the `hurdle` rate in training; otherwise it is retired
  5. the side's pool is pruned to `maxNetworks` (never the bots or the best)
Every step is recorded in the registry, so the league resumes after a crash.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import torch
from torch.utils.tensorboard import SummaryWriter

from rl import checkpoints
from rl.common import Side
from rl.env import WhitechapelEnv
from rl.networks import build
from rl.policies import PolicyMix, make, names
from training import train
from training.league import matches, ratings
from training.league.registry import Player, Registry

LEAGUES = Path(__file__).resolve().parents[1] / "leagues"


@dataclass
class LeagueConfig:
    name: str = "default"
    budget: int = 50_000  # learner decisions per generation
    epoch: int = 10_000  # decisions between the training run's own evaluations
    envs: int = 7
    trainEval: int = 20  # games per evaluation inside a training run
    evalGames: int = 20  # games per evaluation match
    hurdle: float = 0.55  # accept: win rate against the mix in training ...
    margin: float = 0.0  # ... or rating above the parent's by this much
    maxNetworks: int = 10  # per side
    oldShare: float = 0.2  # uniform share of the opponent mix
    hidden: int = 64
    layers: int = 2
    seed: int = 0
    dir: Path = field(default=None)

    def __post_init__(self):
        self.dir = Path(self.dir) if self.dir else LEAGUES / self.name


class League:
    def __init__(self, config: LeagueConfig, trainer: Callable = train.run, log: Callable = print):
        self.config = config
        self.trainer = trainer  # injectable for tests
        self.log = log
        self.registry = Registry(config.dir / "league.sqlite")
        self.writer: Optional[SummaryWriter] = None

    # ---------- setup ----------

    def bootstrap(self):
        """Fill a new registry: the bots, a plain network per side, a round-robin.
        Resumable: an interrupted bootstrap adds what's missing and plays only the
        pairs that haven't met; it is marked done at the very end."""
        if self.registry.flag("bootstrapped"):
            return
        known = {(p.side, p.name) for p in self.registry.players(activeOnly=False)}
        for side in Side:
            for name in names(side):
                if (side, name) not in known:
                    self.registry.addPlayer(side, "bot", name, ratings.START)
            if (side, f"plain-{side.value}") not in known:
                path = self._plainNetwork(side)
                self.registry.addPlayer(side, "network", f"plain-{side.value}", ratings.START, path=str(path))
        self.log("bootstrap: round-robin between every Jack and every police player")
        for jack in self.registry.players(Side.jack):
            for police in self.registry.players(Side.police):
                if not self.registry.hasMatch(jack.id, police.id):
                    self._match(jack, police)
        self.registry.setFlag("bootstrapped")
        self._status()

    def _plainNetwork(self, side: Side) -> Path:
        """A GNN with random weights, saved as a checkpoint: the starting network."""
        torch.manual_seed(self.config.seed + (0 if side == Side.jack else 1))
        env = WhitechapelEnv()
        actor, critic = build("gnn", side, env.observation_space(side), env.action_space(side).n,
                              self.config.hidden, self.config.layers)
        path = self.config.dir / f"plain-{side.value}.pt"
        checkpoints.save(path, side, actor, critic, "gnn", self.config.hidden, self.config.layers,
                         {"run": f"plain-{side.value}", "win_rate": 0.0})
        return path

    # ---------- generations ----------

    def run(self, generations: int = 0):
        """Run `generations` generations (0: forever)."""
        abandoned = self.registry.abandonUnfinished()
        if abandoned:
            self.log(f"resuming: {abandoned} interrupted generation(s) marked rejected")
        self.bootstrap()
        self.writer = SummaryWriter(str(train.TB_LOGS / f"league-{self.config.name}"))
        try:
            done = 0
            while generations == 0 or done < generations:
                self.generation()
                done += 1
        finally:
            self.writer.close()

    def generation(self):
        last = self.registry.lastLearnerSide()
        side = Side.jack if last is None else last.opponent
        parent = self.registry.best(side)
        opponents = self.registry.players(side.opponent)
        weights = ratings.opponentWeights(parent.rating, [o.rating for o in opponents], self.config.oldShare)
        mix = PolicyMix([make(side.opponent, o.spec) for o in opponents], weights)
        gen = self.registry.startGeneration(side, parent.id)
        self.log(f"generation {gen}: {side.value} from {parent.name} ({parent.rating:.0f}) against "
                 + ", ".join(f"{o.name} {w:.0%}" for o, w in zip(opponents, weights)))

        c = self.config
        args = train.parseArgs([
            "--side", side.value, "--opponent", "league-mix", "--episode", "game",
            "--decisions", str(c.budget), "--epoch", str(min(c.epoch, c.budget)), "--envs", str(c.envs),
            "--eval-episodes", str(c.trainEval), "--pass-at", str(c.hurdle),
            "--init", parent.path, "--seed", str(c.seed + gen),
        ])
        result = self.trainer(args, mix, runPrefix=f"league-{c.name}-g{gen}")

        candidate = self.registry.addPlayer(side, "network", result.run, parent.rating,
                                            path=str(result.best), parent=parent.id)
        self.registry.setCandidate(gen, candidate.id)  # a crash from here on retires it
        self._matches([(candidate, o) if side == Side.jack else (o, candidate) for o in opponents])
        candidate = self.registry.player(candidate.id)
        parent = self.registry.player(parent.id)
        accepted = candidate.rating > parent.rating + c.margin or result.bestRate >= c.hurdle
        if not accepted:
            self.registry.retire(candidate.id)
        self.registry.finishGeneration(gen, result.run, result.bestRate, candidate.id, accepted)
        self.log(f"generation {gen}: {candidate.name} rated {candidate.rating:.0f} (parent {parent.rating:.0f}), "
                 f"mix win rate {result.bestRate:.0%}: {'ACCEPTED' if accepted else 'rejected'}")
        self._prune(side)
        self._record(gen, side, candidate, accepted)

    # ---------- helpers ----------

    def _match(self, jack: Player, police: Player):
        self._matches([(jack, police)])

    def _matches(self, pairs):
        """Play all the pairs first, then record the results and rating updates
        in one transaction: a crash midway changes nothing."""
        results, rating = [], {}
        for jack, police in pairs:
            seed = 100_000 + 1_000 * jack.id + police.id  # the same pairing always gets the same games
            res = matches.play(make(Side.jack, jack.spec), make(Side.police, police.spec), self.config.evalGames, seed)
            rj, rp = rating.get(jack.id, self.registry.player(jack.id).rating), rating.get(police.id, self.registry.player(police.id).rating)
            rating[jack.id], rating[police.id] = ratings.update(rj, rp, res.jackScore)
            results.append((jack.id, police.id, res.games, res.jackWins, res.arrests, seed,
                            rating[jack.id], rating[police.id]))
            self.log(f"  {jack.name} vs {police.name}: Jack won {res.jackWins}/{res.games}, "
                     f"{res.arrests} arrested -> {rating[jack.id]:.0f} / {rating[police.id]:.0f}")
        self.registry.recordMatches(results)

    def _prune(self, side: Side):
        """Keep at most maxNetworks networks: drop the lowest-rated, never the best."""
        networks = [p for p in self.registry.players(side) if p.kind == "network"]
        best = self.registry.best(side)
        others = sorted((p for p in networks if p.id != best.id), key=lambda p: (p.rating, -p.id))
        for p in others[: max(0, len(networks) - self.config.maxNetworks)]:
            self.registry.retire(p.id)
            self.log(f"  pruned {p.name} ({p.rating:.0f})")

    def _record(self, gen: int, side: Side, candidate: Player, accepted: bool):
        for s in Side:
            best = self.registry.best(s)
            self.writer.add_scalar(f"league/best_{s.value}_rating", best.rating, gen)
            self.writer.add_scalar(f"league/{s.value}_pool", len(self.registry.players(s)), gen)
        self.writer.add_scalar(f"league/{side.value}_candidate_rating", candidate.rating, gen)
        self.writer.add_scalar(f"league/{side.value}_accepted", float(accepted), gen)
        for p in self.registry.players():
            if p.kind == "bot":
                self.writer.add_scalar(f"league/bot_{p.side.value}_{p.name}", p.rating, gen)
        self.writer.flush()

    def _status(self):
        self.log(status(self.registry))


def status(registry: Registry) -> str:
    lines = []
    for side in Side:
        lines.append(f"{side.value}:")
        for p in sorted(registry.players(side), key=lambda p: -p.rating):
            where = f"  {p.path}" if p.kind == "network" else ""
            lines.append(f"  {p.rating:7.0f}  {p.kind:7s} {p.name}{where}")
    gens = registry.generations()
    accepted = sum(1 for g in gens if g["accepted"])
    lines.append(f"{len(gens)} generations ({accepted} accepted), {registry.matchCount()} matches")
    return "\n".join(lines)
