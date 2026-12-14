import functools
import logging
import random
import shutil

from whitechapel import agents
from whitechapel.agents.checkpoint import Checkpoint
from whitechapel.agents.paths import checkpointPath, portable
from whitechapel.core.game import Game
from whitechapel.core.metrics import WIN
from whitechapel.core.side import Side
from whitechapel.train import paths, train
from whitechapel.train.imports import importName
from whitechapel.train.league import matches, runs
from whitechapel.train.league.deployment import export
from whitechapel.train.league.equilibrium import Equilibrium
from whitechapel.train.league.exploitation import exploited, struggling
from whitechapel.train.league.league_config import LeagueConfig
from whitechapel.train.league.league_curves import LeagueCurves
from whitechapel.train.league.league_train_request import LeagueTrainRequest
from whitechapel.train.league.match_job import MatchJob
from whitechapel.train.league.match_player import MatchPlayer
from whitechapel.train.league.meta_game import MetaGame
from whitechapel.train.league.mixes import MIN_WEIGHT, curriculumWeights, exploiterMix, mainMix, verificationWeights
from whitechapel.train.league.models import BestResponse, Generation, Player, PlayerKind, Role
from whitechapel.train.league.policy_maker import PolicyMaker
from whitechapel.train.league.progress import pool
from whitechapel.train.league.progress_plots import writeReport
from whitechapel.train.league.pruning import pruned
from whitechapel.train.league.registry import Registry
from whitechapel.train.league.run_job import RunJob
from whitechapel.train.league.standings import standings
from whitechapel.train.ppo_config import PPOConfig
from whitechapel.train.train_config import TrainConfig
from whitechapel.train.trainer import Trainer

log = logging.getLogger(__name__)


class League:
    """The self-play league (doc/rl-review.md R6.3): a population, the meta-game
    over it (PSRO, Lanctot et al. 2017), and per side AlphaStar's three
    learners (Vinyals et al. 2019): a main, a main exploiter and a league
    exploiter, with the Nash mix in place of AlphaStar's PFSP.

    The population: the scripted bots of both sides, any imported networks, and
    every snapshot that joined. The table of match results between the two
    populations is the meta-game; its Nash equilibrium gives each side's mix and
    every player's rating (Nash averaging). Every learner starts from its
    side's base network (the warm-up's), and every reset returns to it.

    Each generation:
      1. the start mix: the Nash mix the generation starts from, recorded
      2. mains: per side, the main continues from its latest snapshot (it never
         resets) against the other side's current main, its start mix and the
         past mains and main exploiters it does worse against than against
         the mix; both snapshots join, then play every opponent
      3. main exploiters: per side, a probe against the other side's new main,
         a run against it (with a curriculum of past mains while it
         struggles), and a check match: the snapshot joins once it has
         exploited the main or after `exploiterTimeout` runs, and then the
         learner resets; otherwise it continues next generation
      4. league exploiters: per side, a run against the other side's start mix;
         the snapshot joins, and the learner resets with `leagueResetChance`
      5. every pair that hasn't met plays a match; prune each side towards
         `maxNetworks` networks (only those outside the Nash mix for
         `pruneAfter` generations, lowest rated first; never the pools,
         the latest main or either exploiter's latest snapshot); solve again
      6. each side's benchmark (its config's, measured against and never a
         player) plays every player of the other side it hasn't met, `poolGames`
         games each: the bounds plot's upper line, for every generation
      7. the results so far: the deployment pick to deploy/ and, with
         `progressPlots`, the report (plots, summary and standings) to report/
    Each side has its own budgets, a main's and an exploiter's run: a side
    whose task is harder can get more, and a budget of 0 freezes a side (its
    runs happen and are evaluated as every run is, but its weights never change).
    The runs of a step don't depend on each other, so they train side by side
    (`parallelRuns` at a time): the two mains, then all four exploiters, whose
    probes come before their runs and check matches after.
    A snapshot is the network at the end of its training run. Every step is
    recorded in the registry (each run, probe, check and reset decision), so
    the league resumes after a crash and makes the same decisions.

    The league plays `game`: its first side is the table's rows and its whole
    game is every run's and match's episode. The registry is the caller's to
    open and close. The trainer, the match player and the policy maker are the
    real ones (agents.makePolicy for the game) unless a test hands in others.
    """

    def __init__(
        self,
        config: LeagueConfig,
        registry: Registry,
        game: Game,
        trainer: Trainer[LeagueTrainRequest] = train.run,
        playMatches: MatchPlayer = matches.playJobs,
        makePolicy: PolicyMaker | None = None,
    ):
        self.config, self.registry, self.game = config, registry, game
        self.first, self.second = game.sides
        self.trainer, self.playMatches = trainer, playMatches
        self.makePolicy: PolicyMaker = makePolicy or functools.partial(agents.makePolicy, game)

    def run(self, generations: int = 0):
        """Run `generations` generations (0: forever)."""
        self.bootstrap()
        with LeagueCurves(
            self.game, paths.TB_LOGS / f"league-{self.config.name}", plots=self.config.progressPlots
        ) as curves:
            done = 0
            while generations == 0 or done < generations:
                self.generation(curves)
                done += 1

    # ---------- bootstrap ----------

    def bootstrap(self):
        """Fill a new registry: each side's pool (scripted policies by name, and
        checkpoints, which the league copies), and a match between every pair.
        Resumable: an interrupted bootstrap adds what's missing and plays only
        the pairs that haven't met. A started league keeps its population: a
        pool changed later doesn't change it."""
        if self.registry.flag("bootstrapped"):
            return
        known = {(p.side, p.name) for p in self.registry.players(activeOnly=False)}
        for side in self.game.sides:
            for spec in self.config.side(side).roles.pool:
                if not spec.endswith(".pt"):
                    self.makePolicy(side, spec)  # a name nothing registered fails here, not in a match
                    if (side.value, spec) not in known:
                        self.registry.addPlayer(side, PlayerKind.bot, spec)
                    continue
                path = checkpointPath(spec)
                plays = Checkpoint.load(path).side
                if plays != side.value:
                    raise ValueError(f"{spec} plays {plays}, not {side.value}: it can't be in the {side.value} pool")
                name = importName(path)
                if (side.value, name) not in known:
                    copy = self.config.importsFolder / f"{name}.pt"  # the league keeps its own
                    copy.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(path, copy)
                    self.registry.addPlayer(side, PlayerKind.network, name, path=portable(copy))
        log.info(f"bootstrap: a match between every {self.first.value} and every {self.second.value} player")
        self._playMissing()
        self._solveAndStore()
        self.registry.setFlag("bootstrapped")
        log.info(standings(self.registry, self.game.sides))

    # ---------- generations ----------

    def generation(self, curves: LeagueCurves):
        """One generation, from wherever an interrupted one stopped; its curves to `curves`."""
        generation = self.registry.openGeneration()
        # The mains' snapshots join only once both mains are trained, so while a
        # main is left to train the table is the one the generation started with
        # (even after a crash).
        self._trainAll(
            [
                self._mainJob(generation, side, self._startMix(generation))
                for side in self.game.sides
                if not self._trained(generation, side, Role.main)
            ]
        )
        for side in self.game.sides:
            self._join(generation, side, Role.main)
        # the exploiters measure themselves against the new mains: their matches come first
        self._playMissing()
        roles = [
            r
            for r, on in (
                (Role.exploiter, self.config.mainExploiters),
                (Role.leagueExploiter, self.config.leagueExploiters),
            )
            if on
        ]
        jobs = []
        for role in roles:
            for side in self.game.sides:
                if not self._trained(generation, side, role):
                    jobs.append(self._exploiterJob(generation, side, role))
        self._trainAll(jobs)
        for role in roles:
            for side in self.game.sides:
                if role == Role.exploiter:
                    self._judgeMainExploiter(generation, side)
                else:
                    self._judgeLeagueExploiter(generation, side)
        self._playMissing()
        self._playPool()
        self._playSupport(self._solveAndStore())
        for side in self.game.sides:
            self._prune(side, self._solveAndStore(), generation)
        equilibrium = self._solveAndStore()
        self._playBenchmarks()
        self.registry.finishGeneration(generation.id, equilibrium.value)
        log.info(f"generation {generation.id} done: {self.first.value}'s equilibrium win rate {equilibrium.value:.0%}")
        log.info(standings(self.registry, self.game.sides))
        curves.record(self.registry, generation.id, equilibrium, self._table())
        self._results()

    def _results(self):
        """What a person looks at while the league runs: each side's deployment
        pick, and the report, rewritten every generation."""
        log.info(export(self.registry, self.game.sides, self.config.deployFolder))
        if self.config.progressPlots:
            writeReport(self.game, self.registry, self.config.reportFolder)
            log.info(f"report: {self.config.reportFolder}")

    def _trained(self, generation: Generation, side: Side, role: Role) -> bool:
        response = self.registry.response(generation.id, side, role)
        return response is not None and response.run is not None

    def _join(self, generation: Generation, side: Side, role: Role):
        """The side's snapshot in this role joins the population (once)."""
        response = self._response(generation, side, role)
        if response.championId is None:
            snapshot = self.registry.addChampion(response)
            log.info(f"generation {generation.id}: {side.value} {role.value} {snapshot.name} joins")

    def _startMix(self, generation: Generation) -> dict[int, float]:
        """The Nash mix the generation starts from (both sides, by player id):
        what its mains and league exploiters train against. Solved and recorded
        once, before anyone of this generation joins, so a resumed generation
        trains against the same mix."""
        mix = self.registry.startMix(generation.id)
        if not mix:
            equilibrium = self._equilibrium()
            mix = {**equilibrium.weights[self.first.value], **equilibrium.weights[self.second.value]}
            self.registry.recordStartMix(generation.id, mix)
        return mix

    # ---------- the main ----------

    def _mainJob(self, generation: Generation, side: Side, nash: dict[int, float]) -> RunJob:
        """The side's main: from its latest snapshot (the base network at first),
        against the other side's current main, its Nash mix, and the past mains
        and main exploiters it does worse against than against the mix."""
        parent = self.registry.latestChampion(side, Role.main)
        init = self._pathOf(parent) if parent is not None else self._base(side)
        opponents = self.registry.players(side.opponent)
        otherMain = self.registry.latestChampion(side.opponent, Role.main)
        verification: dict[int, float] = {}
        if parent is not None:
            table = self._table()
            pastMains = [
                o
                for o in opponents
                if o.role in (Role.main, Role.exploiter) and (otherMain is None or o.id != otherMain.id)
            ]
            verification = verificationWeights(parent.rating, {o.id: table.winRate(parent, o) for o in pastMains})
        weights = mainMix(
            otherMain.id if otherMain is not None else None,
            {o.id: nash.get(o.id, 0.0) for o in opponents},
            verification,
            self.config,
        )
        response = self._start(generation, side, Role.main, parent, init, opponents, weights)
        return self._job(generation, response, opponents, weights, "league-mix")

    # ---------- the main exploiter ----------

    def _exploiterJob(self, generation: Generation, side: Side, role: Role) -> RunJob:
        return (
            self._mainExploiterJob(generation, side)
            if role == Role.exploiter
            else self._leagueExploiterJob(generation, side)
        )

    def _judgeMainExploiter(self, generation: Generation, side: Side):
        """Once the side's main exploiter has trained against the other side's
        new main, a check match decides whether its snapshot joins (and it resets)."""
        response = self._response(generation, side, Role.exploiter)
        verdict = self.registry.verdict(response.id)
        if verdict is None or verdict.joins is None:
            self._checkMainExploiter(generation, side, response)
            verdict = self.registry.verdict(response.id)
        if verdict is not None and verdict.joins:
            self._join(generation, side, Role.exploiter)

    def _mainExploiterJob(self, generation: Generation, side: Side) -> RunJob:
        """Probe the target main from where the exploiter starts; while it
        struggles, part of its games go to past mains it has a chance against."""
        parent, init = self._exploiterStart(side, Role.exploiter)
        target = self._newMain(generation, side.opponent)
        mixRate = self._mixRate(generation, side, target)
        opponents = self.registry.players(side.opponent)
        probe = self._probes(generation, side, init, [target])[target.id]
        curriculum: dict[int, float] = {}
        if struggling(probe, mixRate, self.config.struggleShare):
            pastMains = [
                o
                for o in opponents
                if o.kind == PlayerKind.network and o.role in (Role.main, None) and o.id != target.id
            ]
            curriculum = curriculumWeights(self._probes(generation, side, init, pastMains))
        log.info(
            f"generation {generation.id}: {side.value} {Role.exploiter.value} probe: {probe:.0%} against "
            f"{target.name}, its side's mix {mixRate:.0%}" + (", with a curriculum" if curriculum else "")
        )
        weights = exploiterMix(target.id, curriculum, self.config.curriculumShare)
        response = self._start(generation, side, Role.exploiter, parent, init, opponents, weights)
        self.registry.recordProbe(response.id, mixRate=mixRate, probeRate=probe, curriculum=bool(curriculum))
        return self._job(generation, response, opponents, weights, "main")

    def _checkMainExploiter(self, generation: Generation, side: Side, response: BestResponse):
        """The check match against the target main: the snapshot joins if it has
        exploited the main or its timeout has run out, and then it resets."""
        target = self._newMain(generation, side.opponent)
        verdict = self.registry.verdict(response.id)
        mixRate = verdict.mixRate if verdict is not None and verdict.mixRate is not None else None
        if mixRate is None:
            mixRate = self._mixRate(generation, side, target)
        rate = self._probes(generation, side, self._pathOfRun(response), [target])[target.id]
        hit = exploited(rate, mixRate, self.config.exploitGap)
        runs = self.registry.runsSinceReset(side, Role.exploiter, generation.id)
        joins = hit or runs >= self.config.exploiterTimeout
        self.registry.recordJudgement(response.id, joins=joins, resets=joins, checkRate=rate, exploited=hit)
        threshold = mixRate + self.config.exploitGap * (1.0 - mixRate)
        outcome = "exploited it" if hit else ("timed out" if joins else "continues")
        log.info(
            f"generation {generation.id}: {side.value} {Role.exploiter.value} check: {rate:.0%} against "
            f"{target.name} (exploited at {threshold:.0%}), run {runs} since its reset: {outcome}"
        )

    def _mixRate(self, generation: Generation, side: Side, target: Player) -> float:
        """How often `side`'s Nash mix at the start of the generation beats
        `target`: only those pairs need to have played."""
        mix = self._startMix(generation)
        own = [p for p in self.registry.players(side) if mix.get(p.id, 0.0) > MIN_WEIGHT]
        rows, columns = (own, [target]) if side == self.first else ([target], own)
        return 1.0 - MetaGame.of(rows, columns, self.registry.matches()).payoff(target, mix)

    def _probes(self, generation: Generation, side: Side, spec: str, opponents: list[Player]) -> dict[int, float]:
        """The win rates of `side`'s network `spec` against league players, by
        player id, over an evaluation match each (played in parallel)."""
        jobs = {}
        for o in opponents:
            firstSpec, secondSpec = (spec, o.spec) if side == self.first else (o.spec, spec)
            jobs[MatchJob(firstSpec, secondSpec, self.config.evalGames, matches.probeSeed(generation.id, o.id))] = o.id
        rates = {}
        for job, res in self.playMatches(self.game, list(jobs), self.config.envs):
            firstRate = res.rate(WIN, self.first)
            rates[jobs[job]] = firstRate if side == self.first else 1.0 - firstRate
        return rates

    # ---------- the league exploiter ----------

    def _leagueExploiterJob(self, generation: Generation, side: Side) -> RunJob:
        """The side's league exploiter: trains against the other side's Nash mix."""
        parent, init = self._exploiterStart(side, Role.leagueExploiter)
        nash = self._startMix(generation)
        opponents = self.registry.players(side.opponent)
        weights = {o.id: nash.get(o.id, 0.0) for o in opponents}
        response = self._start(generation, side, Role.leagueExploiter, parent, init, opponents, weights)
        return self._job(generation, response, opponents, weights, "nash-mix")

    def _judgeLeagueExploiter(self, generation: Generation, side: Side):
        """Once trained, the league exploiter's snapshot joins, and the learner
        resets with `leagueResetChance` (a seeded draw, recorded)."""
        response = self._response(generation, side, Role.leagueExploiter)
        verdict = self.registry.verdict(response.id)
        if verdict is None or verdict.joins is None:
            draw = random.Random(self.config.seed * 1_000_003 + 2 * generation.id + self._sideIndex(side)).random()
            resets = draw < self.config.leagueResetChance
            self.registry.recordJudgement(response.id, joins=True, resets=resets)
            log.info(
                f"generation {generation.id}: {side.value} {Role.leagueExploiter.value} "
                + ("resets to the base network" if resets else "continues")
            )
        self._join(generation, side, Role.leagueExploiter)

    # ---------- runs ----------

    def _base(self, side: Side) -> str:
        """The side's base network: the league's own copy (base/), made from the
        warm-up's the first time, so a resumed league needs no warm-up."""
        copy = self.config.basePath(side)
        if not copy.exists():
            copy.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(checkpointPath(self.config.base(side)), copy)
        return portable(copy)

    def _exploiterStart(self, side: Side, role: Role) -> tuple[Player | None, str]:
        """Where an exploiter's next run starts: its last run's end, unless that
        run reset it (or it has none yet): then the base network."""
        last = self.registry.lastRun(side, role)
        if last is None or self.registry.resets(last):
            return None, self._base(side)
        parent = self.registry.player(last.championId) if last.championId is not None else None
        return parent, self._pathOfRun(last)

    def _newMain(self, generation: Generation, side: Side) -> Player:
        """The side's main snapshot from this generation."""
        return self.registry.player(self._championId(self._response(generation, side, Role.main)))

    def _start(
        self,
        generation: Generation,
        side: Side,
        role: Role,
        parent: Player | None,
        init: str,
        opponents: list[Player],
        weights: dict[int, float],
    ) -> BestResponse:
        """A new training run on record (an interrupted one starts over)."""
        members = [o for o in opponents if weights.get(o.id, 0.0) > MIN_WEIGHT]
        log.info(
            f"generation {generation.id}: {side.value} {role.value} from {parent.name if parent else init} "
            f"against " + ", ".join(f"{o.name} {weights[o.id]:.0%}" for o in members)
        )
        return self.registry.startResponse(generation.id, side, role, parent.id if parent else None, init)

    def _job(
        self,
        generation: Generation,
        response: BestResponse,
        opponents: list[Player],
        weights: dict[int, float],
        against: str,
    ) -> RunJob:
        """The run to do: its learner against `opponents`, one drawn per game by weight."""
        side, role = self.game.side(response.side), response.role
        members = [o for o in opponents if weights.get(o.id, 0.0) > MIN_WEIGHT]
        return RunJob(
            responseId=response.id,
            config=self._trainConfig(side, role, response.init, against, generation.id),
            opponentSpecs=tuple(o.spec for o in members),
            weights=tuple(weights[o.id] for o in members),
            runPrefix=f"league-{self.config.name}-g{generation.id}{role.runSuffix}",
            checkpoints=self.config.runsFolder,
            generation=generation.id,
            role=role,
        )

    def _trainAll(self, jobs: list[RunJob]):
        """Train the runs side by side, recording each as it finishes."""
        for job, result in runs.trainJobs(self.game, jobs, self.config.parallelRuns, self.trainer, self.makePolicy):
            # the snapshot is the network at the end of the run: the run's "best"
            # checkpoint can be its untrained start (the first evaluation), and the
            # best of several noisy evaluations favours a lucky one
            self.registry.finishResponse(
                job.responseId, result.run, portable(result.last), result.lastRate, result.randomRate
            )
            log.info(
                f"generation {job.generation}: {job.config.side.value} {job.role.value} {result.run}: "
                f"{result.lastRate:.0%} against its opponents at the end (best {result.bestRate:.0%}, "
                f"random {result.randomRate:.0%})"
            )

    def _trainConfig(self, side: Side, role: Role, init: str, against: str, generation: int) -> TrainConfig:
        """A league run: whole games, the whole budget (a main's own), from `init`."""
        c = self.config
        seed = c.seed + 6 * generation + 2 * list(Role).index(role) + self._sideIndex(side)
        table = c.side(side)
        budget = table.mainBudget if role == Role.main else table.exploiterBudget
        return TrainConfig(
            side=side,
            opponentLabel=against,
            episode=self.game.episodes[-1],
            fullBudget=True,
            decisions=budget,
            epoch=budget if c.epoch <= 0 else min(c.epoch, budget),
            envs=c.envs,
            evalEpisodes=c.trainEval,
            seed=seed,
            rewards=self.game.defaultRewards(),  # on the run's record
            init=init,
            ppo=PPOConfig(learningRate=c.learningRate),
        )

    # ---------- matches, equilibrium, pruning ----------

    def _playMissing(self):
        """A match for every active pair that hasn't met, played in parallel;
        each is recorded as soon as it's played, so an interrupted round plays
        only what's left."""
        jobs = {}
        for first in self.registry.players(self.first):
            for second in self.registry.players(self.second):
                if not self.registry.hasMatch(first.id, second.id):
                    seed = matches.matchSeed(first.id, second.id)
                    jobs[MatchJob(first.spec, second.spec, self.config.evalGames, seed)] = (first, second)
        self._recordMatches(jobs)

    def _recordMatches(self, jobs: dict[MatchJob, tuple[Player, Player]]):
        """Play the matches in parallel, recording each as soon as it's played,
        with the games that met the game's own metric (its first after "win";
        none if it has none: the registry keeps one count)."""
        metric = next((m for m in self.game.metrics if m != WIN), None)
        for job, res in self.playMatches(self.game, list(jobs), self.config.envs):
            first, second = jobs[job]
            wins, hits = res.winsOf(self.first), res.hits.get(metric, 0) if metric is not None else 0
            self.registry.addMatch(first.id, second.id, res.games, wins, hits, job.seed)
            met = f", {hits} {metric}" if metric is not None else ""
            log.info(f"  {first.name} vs {second.name}: {self.first.value} won {wins}/{res.games}{met}")

    def _playSupport(self, equilibrium: Equilibrium):
        """More games for every pair of players in the Nash mix, up to
        `supportGames` each: the mix and the ratings are solved on those cells,
        and a 20-game match leaves each of them ±20 points uncertain. The extra
        games continue the pair's first match's seeds. (A generation resumed in
        the middle of this tops up from the table as it then stands.)"""
        support = {
            side: [
                p for p in self.registry.players(side) if equilibrium.weights[side.value].get(p.id, 0.0) > MIN_WEIGHT
            ]
            for side in self.game.sides
        }
        pairs = [(first, second) for first in support[self.first] for second in support[self.second]]
        self._topUp(pairs, self.config.supportGames, "pairs in the Nash mix")

    def _playPool(self):
        """More games for every active main against each player of its fixed
        pool (the other side's pool), up to `poolGames` each: its
        strength, the progress plots' main line, is measured on them."""
        pairs = []
        for side in self.game.sides:
            for main in self.registry.players(side):
                if main.role == Role.main:
                    pairs += [(main, o) if side == self.first else (o, main) for o in pool(self.registry, side)]
        self._topUp(pairs, self.config.poolGames, "mains against their fixed pool")

    def _playBenchmarks(self):
        """Each side's benchmark against every active player of the other side it
        hasn't met, `poolGames` games each, recorded as each is played: its rate
        against any generation's Nash mix comes from these."""
        if self.config.poolGames <= 0:
            return
        for side in self.game.sides:
            name = self.config.side(side).benchmark
            if name is None:
                continue
            met = {m.opponentId for m in self.registry.benchmarkMatches(side, name)}
            jobs = {}
            for o in self.registry.players(side.opponent):
                if o.id not in met:
                    specs = (name, o.spec) if side == self.first else (o.spec, name)
                    jobs[MatchJob(*specs, self.config.poolGames, matches.benchmarkSeed(o.id))] = o
            if jobs:
                log.info(f"the {side.value} benchmark {name} against {len(jobs)} {side.opponent.value} players")
            for job, res in self.playMatches(self.game, list(jobs), self.config.envs):
                opponent = jobs[job]
                wins = res.winsOf(side)
                self.registry.addBenchmarkMatch(side, name, opponent.id, res.games, wins, job.seed)
                log.info(f"  {name} vs {opponent.name}: {side.value} won {wins}/{res.games}")

    def _topUp(self, pairs: list[tuple[Player, Player]], games: int, what: str):
        """Play each (first side, second side) pair up to `games` games in all,
        continuing its first match's seeds."""
        played: dict[tuple[int, int], int] = {}
        for m in self.registry.matches():
            played[(m.firstId, m.secondId)] = played.get((m.firstId, m.secondId), 0) + m.games
        jobs = {}
        for first, second in pairs:
            done = played.get((first.id, second.id), 0)
            if done < games:
                seed = matches.matchSeed(first.id, second.id) + done
                jobs[MatchJob(first.spec, second.spec, games - done, seed)] = (first, second)
        if jobs:
            log.info(f"more games for the {len(jobs)} {what} that need them")
        self._recordMatches(jobs)

    def _table(self) -> MetaGame:
        """The meta-game of the active population (every pair must have played)."""
        return MetaGame.of(
            self.registry.players(self.first), self.registry.players(self.second), self.registry.matches()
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
        `pruneAfter` generations; never a bot, an import, the latest main or
        either exploiter's latest snapshot."""
        networks = [p for p in self.registry.players(side) if p.kind == PlayerKind.network]
        latest = (self.registry.latestChampion(side, role) for role in Role)
        poolNetworks = (p for p in networks if p.role is None)  # the pool's checkpoints: never pruned
        protected = {p.id for p in latest if p is not None} | {p.id for p in poolNetworks}
        weights, ratings = equilibrium.weights[side.value], equilibrium.ratings[side.value]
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

    def _sideIndex(self, side: Side) -> int:
        """The side's place in the game's order, which a run's seed and a reset draw count in."""
        return self.game.sides.index(side)

    @staticmethod
    def _pathOf(player: Player) -> str:
        if player.path is None:
            raise ValueError(f"{player.name} has no checkpoint")
        return player.path

    @staticmethod
    def _pathOfRun(run: BestResponse) -> str:
        if run.path is None:
            raise ValueError(f"run {run.run} has no checkpoint")
        return run.path

    @staticmethod
    def _championId(run: BestResponse) -> int:
        if run.championId is None:
            raise ValueError(f"run {run.run} hasn't joined the population")
        return run.championId
