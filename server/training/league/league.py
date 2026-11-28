from pathlib import Path
from typing import Callable, List, Optional, Tuple

import torch
from torch.utils.tensorboard import SummaryWriter

from rl import checkpoints
from rl.side import Side
from rl.env import WhitechapelEnv
from rl.networks import build
from rl.policies import PolicyMix, make, names
from training import train
from training.league import matches, ratings
from training.league.league_config import LeagueConfig
from training.league.models import Match, Player, PlayerKind
from training.league.paths import portable
from training.league.registry import Registry
from training.league.standings import standings


class League:
    """The self-play league (doc/rl-review.md R6.3).

    Bootstrap (new registry): the scripted bots of both sides plus one `plain`
    network per side (a GNN with random weights), rated by a round-robin.

    Then, generation after generation, sides alternating:
      1. the learner starts from its side's best-rated network
      2. it trains (training/train.py) on whole games against a mix of the other
         side's pool, one opponent per game, drawn by prioritised fictitious
         self-play plus a uniform share of every player (nothing is forgotten)
      3. the candidate plays evaluation matches against every opponent; Elo
         ratings are updated from the real results
      4. it joins the pool if it out-rates its parent by `margin`, or beat the
         mix in training by `hurdleGain` more than a random learner of its side
         does; otherwise it is retired
      5. the side's pool is pruned to `maxNetworks` (never the bots or the best)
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

    # ---------- bootstrap ----------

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
                    self.registry.addPlayer(side, PlayerKind.bot, name, ratings.START)
            plain = f"plain-{side.value}"
            if (side, plain) not in known:
                path = self._plainNetwork(side)
                self.registry.addPlayer(side, PlayerKind.network, plain, ratings.START, path=portable(path))
        self.log("bootstrap: round-robin between every Jack and every police player")
        for jack in self.registry.players(Side.jack):
            for police in self.registry.players(Side.police):
                if not self.registry.hasMatch(jack.id, police.id):
                    self._matches([(jack, police)])
        self.registry.setFlag("bootstrapped")
        self.log(standings(self.registry))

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

        result = self.trainer(self._trainArgs(side, parent, gen), mix, runPrefix=f"league-{self.config.name}-g{gen}")

        candidate = self.registry.addPlayer(side, PlayerKind.network, result.run, parent.rating,
                                            path=portable(result.best), parent=parent.id)
        self.registry.setCandidate(gen, candidate.id)  # a crash from here on retires it
        self._matches([(candidate, o) if side == Side.jack else (o, candidate) for o in opponents])
        accepted = candidate.rating > parent.rating + self.config.margin or result.passed
        if not accepted:
            self.registry.retire(candidate.id)
        self.registry.finishGeneration(gen, result.run, result.bestRate, result.randomRate, candidate.id, accepted)
        self.log(f"generation {gen}: {candidate.name} rated {candidate.rating:.0f} (parent {parent.rating:.0f}), "
                 f"mix win rate {result.bestRate:.0%} (random {result.randomRate:.0%}, pass at {result.passAt:.0%}): "
                 f"{'ACCEPTED' if accepted else 'rejected'}")
        self._prune(side)
        self._record(gen, side, candidate, accepted)

    def _trainArgs(self, side: Side, parent: Player, gen: int):
        c = self.config
        return train.parseArgs([
            "--side", side.value, "--opponent", "league-mix", "--episode", "game",
            "--decisions", str(c.budget), "--epoch", str(min(c.epoch, c.budget)), "--envs", str(c.envs),
            "--eval-episodes", str(c.trainEval), "--target", str(c.hurdleGain),
            "--init", parent.path, "--seed", str(c.seed + gen),
        ])

    # ---------- matches, pruning, records ----------

    def _matches(self, pairs: List[Tuple[Player, Player]]):
        """Play all the (jack, police) pairs first, then record the results and
        rating updates in one transaction: a crash midway changes nothing."""
        played, rating = [], {}
        for jack, police in pairs:
            seed = 100_000 + 1_000 * jack.id + police.id  # the same pairing always gets the same games
            res = matches.play(make(Side.jack, jack.spec), make(Side.police, police.spec), self.config.evalGames, seed)
            rj, rp = rating.get(jack.id, jack.rating), rating.get(police.id, police.rating)
            rating[jack.id], rating[police.id] = ratings.update(rj, rp, res.jackScore)
            played.append(Match(jackId=jack.id, policeId=police.id, games=res.games,
                                jackWins=res.jackWins, arrests=res.arrests, seed=seed))
            self.log(f"  {jack.name} vs {police.name}: Jack won {res.jackWins}/{res.games}, "
                     f"{res.arrests} arrested -> {rating[jack.id]:.0f} / {rating[police.id]:.0f}")
        self.registry.recordMatches(played, rating)

    def _prune(self, side: Side):
        """Keep at most maxNetworks networks: drop the lowest-rated, never the best."""
        networks = [p for p in self.registry.players(side) if p.kind == PlayerKind.network]
        best = self.registry.best(side)
        others = sorted((p for p in networks if p.id != best.id), key=lambda p: (p.rating, -p.id))
        for p in others[: max(0, len(networks) - self.config.maxNetworks)]:
            self.registry.retire(p.id)
            self.log(f"  pruned {p.name} ({p.rating:.0f})")

    def _record(self, gen: int, side: Side, candidate: Player, accepted: bool):
        """The league's TensorBoard curves (league-<name>)."""
        for s in Side:
            self.writer.add_scalar(f"league/best_{s.value}_rating", self.registry.best(s).rating, gen)
            self.writer.add_scalar(f"league/{s.value}_pool", len(self.registry.players(s)), gen)
        self.writer.add_scalar(f"league/{side.value}_candidate_rating", candidate.rating, gen)
        self.writer.add_scalar(f"league/{side.value}_accepted", float(accepted), gen)
        for p in self.registry.players():
            if p.kind == PlayerKind.bot:
                self.writer.add_scalar(f"league/bot_{p.side.value}_{p.name}", p.rating, gen)
        self.writer.flush()
