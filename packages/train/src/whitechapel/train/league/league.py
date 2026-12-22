import functools
import logging
import random

from whitechapel import agents
from whitechapel.agents.paths import portable
from whitechapel.core.game import Game
from whitechapel.core.population import Population, population, populationsOf
from whitechapel.train import parallel_runs, paths
from whitechapel.train.league.deployment import export
from whitechapel.train.league.exploitation import exploited, struggling
from whitechapel.train.league.finished_run import FinishedRun
from whitechapel.train.league.league_config import LeagueConfig
from whitechapel.train.league.league_curves import LeagueCurves
from whitechapel.train.league.league_run_job import LeagueRunJob
from whitechapel.train.league.league_workers import LeagueWorkers
from whitechapel.train.league.learner_slot import LearnerSlot
from whitechapel.train.league.matchmaker import Matchmaker
from whitechapel.train.league.meta_game import MetaGame
from whitechapel.train.league.mixes import curriculumWeights, exploiterMix, inMix, mainMix, verificationWeights
from whitechapel.train.league.models import BestResponse, Generation, Milestone, Player, PlayerKind, Role
from whitechapel.train.league.opponent_mix import OpponentMix
from whitechapel.train.league.pool_judge import PoolJudge
from whitechapel.train.league.progress_plots import writeReport
from whitechapel.train.league.registry import Registry
from whitechapel.train.league.roster import Roster
from whitechapel.train.league.run_judge import RunJudge
from whitechapel.train.league.standings import standings
from whitechapel.train.policy_maker import PolicyMaker
from whitechapel.train.train_config import TrainConfig

log = logging.getLogger(__name__)


class League:
    """The self-play league (doc/rl-review.md R6.3): its players, the meta-game
    over them (PSRO, Lanctot et al. 2017), and per population AlphaStar's three
    learners (Vinyals et al. 2019): a main, a main exploiter and a league
    exploiter, with the Nash mix in place of AlphaStar's PFSP.

    A population (core/population.py) plays against its opponents: the other
    population of an asymmetric game, itself in a symmetric one (self-play), so
    "the opponents" below is either. The players: each population's scripted
    bots, any imported networks, and every snapshot that joined. The table of
    match results is the meta-game; its Nash equilibrium gives each population's
    mix and every player's rating (Nash averaging). Every learner starts from its
    population's base network (the warm-up's), and every reset returns to it.

    Each generation:
      1. the start mix: the Nash mix the generation starts from, recorded
      2. mains: per population, the main continues from its latest snapshot (it
         never resets) against the opponents' current main, their start mix and the
         past mains and main exploiters it does worse against than against
         the mix; both snapshots join; per population the generation's verdict
         (PoolJudge: the new main against the best earlier main on the fixed
         pool); then the new mains play every opponent
      3. main exploiters: per population, a probe against the opponents' new main,
         a run against it (with a curriculum of past mains while it
         struggles), and a check match: the snapshot joins once it has
         exploited the main or after `exploiterTimeout` runs, and then the
         learner resets; otherwise it continues next generation
      4. league exploiters: per population, a run against the opponents' start mix;
         the snapshot joins, and the learner resets with `leagueResetChance`
      5. every pair plays until its cell is precise, the pairs in the Nash
         mix to a tighter precision; prune each population towards
         `maxNetworks` networks (only those outside the Nash mix for
         `pruneAfter` generations, lowest rated first; never the pools,
         the latest main or either exploiter's latest snapshot); solve again
      6. each population's benchmark (its config's, measured against and never
         a player) plays every opponent until its rate is as precise as the
         support's: the bounds plot's upper line, for every generation
      7. the results so far: the deployment pick to deploy/ and, with
         `progressPlots`, the report (plots, summary and standings) to report/
    Each population has its own budgets, a main's and an exploiter's run: a
    population whose task is harder can get more, and a budget of 0 freezes it
    (its runs happen and are judged as every run is, but its weights never
    change). The runs of a step don't depend on each other, so they train side
    by side (`parallelRuns` at a time): the mains, then the exploiters, whose
    probes come before their runs and check matches after. Every run, once
    trained, gets its verdict (RunJudge: its end network against its start
    network, on the same games against its opponents); the runs themselves
    play no evaluation games.
    A snapshot is the network at the end of its training run. Every step is
    recorded in the registry (each run, its opponents and verdict, probe,
    check and reset decision, each verdict), so the league resumes after a
    crash and makes the same decisions. No evaluation has a fixed number of
    games: each plays until it has said enough (train/matches/).

    The league plays `game`: its first population is the table's rows and its
    whole game is every run's and match's episode. The registry is the caller's
    to open and close. Its players and their meta-game are its Roster, its
    evaluation matches its Matchmaker; the trainer, the match player and the
    policy maker (LeagueWorkers) are the real ones unless a test hands in others.
    """

    def __init__(self, config: LeagueConfig, registry: Registry, game: Game, workers: LeagueWorkers | None = None):
        workers = workers or LeagueWorkers()
        self.config, self.registry, self.game = config, registry, game
        self.populations = populationsOf(game)
        self.trainer = workers.trainer
        self.makePolicy: PolicyMaker = workers.makePolicy or functools.partial(agents.makePolicy, game)
        self.roster = Roster(config, registry, game, self.makePolicy)
        self.matchmaker = Matchmaker(config, registry, game, workers.playMatches)
        self.poolJudge = PoolJudge(config, game, self.matchmaker)
        self.runJudge = RunJudge(config, registry, game, workers.playMatches)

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

    def bootstrap(self):
        """Fill a new registry: each population's pool and every pair's cell of the table.
        Resumable: an interrupted bootstrap adds what's missing and plays only
        the games still missing. A started league keeps its population: a
        pool changed later doesn't change it."""
        if self.registry.generations.passed(Milestone.bootstrapped):
            return
        self.roster.addPools()
        log.info("bootstrap: every pair of players who play each other, until its cell is precise")
        self.matchmaker.playCells()
        self.roster.solveAndStore()
        self.registry.generations.mark(Milestone.bootstrapped)
        log.info(standings(self.registry, self.populations))

    # ---------- generations ----------

    def generation(self, curves: LeagueCurves):
        """One generation, from wherever an interrupted one stopped; its curves to `curves`."""
        generation = self.registry.generations.open()
        self._trainMains(generation)
        for players in self.populations:
            self.poolJudge.judge(generation.id, players)
        # the exploiters measure themselves against the new mains: their matches come first
        self.matchmaker.playCells()
        roles = self._exploiterRoles()
        self._trainAll([self._exploiterJob(slot) for slot in self._untrained(generation, roles)])
        self._judgeRuns(generation)
        for role in roles:
            for players in self.populations:
                self._judge(LearnerSlot(generation.id, players, role))
        self.matchmaker.playCells()
        self.matchmaker.playSupport(self.roster.solveAndStore())
        for players in self.populations:
            self.roster.prune(players, self.roster.solveAndStore(), generation.id)
        self._finish(generation, curves)

    def _trainMains(self, generation: Generation):
        """The mains, then they join. The snapshots join only once every main is
        trained, so while a main is left to train the table is the one the
        generation started with (even after a crash)."""
        startMix = self.roster.startMix(generation.id)
        self._trainAll([self._mainJob(slot, startMix) for slot in self._untrained(generation, [Role.main])])
        self._judgeRuns(generation)
        for players in self.populations:
            self.roster.join(LearnerSlot(generation.id, players, Role.main))

    def _judgeRuns(self, generation: Generation):
        """Every finished run of the generation without a verdict gets one
        (also those a crash left unjudged)."""
        for response in self.registry.generations.responses():
            if response.generationId == generation.id:
                self.runJudge.judge(response)

    def _exploiterRoles(self) -> list[Role]:
        """The exploiters the config turns on."""
        on = ((Role.exploiter, self.config.mainExploiters), (Role.leagueExploiter, self.config.leagueExploiters))
        return [role for role, enabled in on if enabled]

    def _untrained(self, generation: Generation, roles: list[Role]) -> list[LearnerSlot]:
        """The slots of these roles, one per population each, whose run isn't on record yet."""
        slots = [LearnerSlot(generation.id, players, role) for role in roles for players in self.populations]
        return [slot for slot in slots if not self._trained(slot)]

    def _finish(self, generation: Generation, curves: LeagueCurves):
        """The generation's last steps: its equilibrium, the benchmarks, its record and its results."""
        equilibrium = self.roster.solveAndStore()
        self.matchmaker.playBenchmarks()
        self.registry.generations.finish(generation.id, equilibrium.value)
        first = self.populations[0].name
        log.info(f"generation {generation.id} done: {first}'s equilibrium win rate {equilibrium.value:.0%}")
        log.info(standings(self.registry, self.populations))
        curves.record(self.registry, generation.id, equilibrium, self.roster.table())
        self._results()

    def _results(self):
        """What a person looks at while the league runs: each population's deployment
        pick, and the report, rewritten every generation."""
        log.info(export(self.registry, self.populations, self.config.deployFolder))
        if self.config.progressPlots:
            writeReport(self.game, self.registry, self.config.reportFolder)
            log.info(f"report: {self.config.reportFolder}")

    def _trained(self, slot: LearnerSlot) -> bool:
        response = self.registry.generations.response(slot.generation, slot.population, slot.role)
        return response is not None and response.run is not None

    # ---------- the main ----------

    def _mainJob(self, slot: LearnerSlot, nash: dict[int, float]) -> LeagueRunJob:
        """The population's main: from its latest snapshot (the base network at
        first), against the opponents' current main, their Nash mix, and the past
        mains and main exploiters it does worse against than against the mix."""
        players = slot.population
        parent = self.registry.players.latestChampion(players, Role.main)
        init = self._pathOf(parent) if parent is not None else self.roster.base(players)
        opponents = self.registry.players.all(self._opponents(players))
        otherMain = self.registry.players.latestChampion(self._opponents(players), Role.main)
        verification = self._verification(parent, opponents, otherMain) if parent is not None else {}
        weights = mainMix(
            otherMain.id if otherMain is not None else None,
            {o.id: nash.get(o.id, 0.0) for o in opponents},
            verification,
            self.config,
        )
        mix = OpponentMix(opponents, weights)
        return self._job(self._start(slot, parent, init, mix), mix, "league-mix")

    def _verification(self, parent: Player, opponents: list[Player], otherMain: Player | None) -> dict[int, float]:
        """The main's verification opponents: the past mains and main exploiters
        (not the opponents' current main) it does worse against than the mix."""
        table = self.roster.table()
        pastMains = [
            o
            for o in opponents
            if o.role in (Role.main, Role.exploiter) and (otherMain is None or o.id != otherMain.id)
        ]
        return verificationWeights(parent.rating, {o.id: table.winRate(parent, o) for o in pastMains})

    # ---------- the exploiters ----------

    def _exploiterJob(self, slot: LearnerSlot) -> LeagueRunJob:
        return self._mainExploiterJob(slot) if slot.role == Role.exploiter else self._leagueExploiterJob(slot)

    def _judge(self, slot: LearnerSlot):
        if slot.role == Role.exploiter:
            self._judgeMainExploiter(slot)
        else:
            self._judgeLeagueExploiter(slot)

    def _judgeMainExploiter(self, slot: LearnerSlot):
        """Once the population's main exploiter has trained against the opponents'
        new main, a check match decides whether its snapshot joins (and it resets)."""
        response = self.roster.response(slot)
        verdict = self.registry.generations.verdict(response.id)
        if verdict is None or verdict.joins is None:
            self._checkMainExploiter(slot, response)
            verdict = self.registry.generations.verdict(response.id)
        if verdict is not None and verdict.joins:
            self.roster.join(slot)

    def _mainExploiterJob(self, slot: LearnerSlot) -> LeagueRunJob:
        """Probe the target main from where the exploiter starts; while it
        struggles, part of its games go to past mains it has a chance against."""
        players = slot.population
        parent, init = self._exploiterStart(players, Role.exploiter)
        target = self._newMain(slot.generation, self._opponents(players))
        mixRate = self._mixRate(slot.generation, players, target)
        opponents = self.registry.players.all(self._opponents(players))
        probe = self.matchmaker.probes(slot.generation, players, init, [target])[target.id]
        curriculum: dict[int, float] = {}
        if struggling(probe, mixRate, self.config.struggleShare):
            pastMains = [
                o
                for o in opponents
                if o.kind == PlayerKind.network and o.role in (Role.main, None) and o.id != target.id
            ]
            curriculum = curriculumWeights(self.matchmaker.probes(slot.generation, players, init, pastMains))
        log.info(
            f"generation {slot.generation}: {players.name} {Role.exploiter.value} probe: {probe:.0%} against "
            f"{target.name}, its population's mix {mixRate:.0%}" + (", with a curriculum" if curriculum else "")
        )
        mix = OpponentMix(opponents, exploiterMix(target.id, curriculum, self.config.curriculumShare))
        response = self._start(slot, parent, init, mix)
        self.registry.generations.recordProbe(
            response.id, mixRate=mixRate, probeRate=probe, curriculum=bool(curriculum)
        )
        return self._job(response, mix, "main")

    def _checkMainExploiter(self, slot: LearnerSlot, response: BestResponse):
        """The check match against the target main: the snapshot joins if it has
        exploited the main or its timeout has run out, and then it resets."""
        players, generation = slot.population, slot.generation
        target = self._newMain(generation, self._opponents(players))
        verdict = self.registry.generations.verdict(response.id)
        mixRate = verdict.mixRate if verdict is not None and verdict.mixRate is not None else None
        if mixRate is None:
            mixRate = self._mixRate(generation, players, target)
        rate = self.matchmaker.probes(generation, players, self._pathOfRun(response), [target])[target.id]
        hit = exploited(rate, mixRate, self.config.exploitGap)
        runs = self.registry.generations.runsSinceReset(players, Role.exploiter, generation)
        joins = hit or runs >= self.config.exploiterTimeout
        self.registry.generations.recordJudgement(response.id, joins=joins, resets=joins, checkRate=rate, exploited=hit)
        threshold = mixRate + self.config.exploitGap * (1.0 - mixRate)
        outcome = "exploited it" if hit else ("timed out" if joins else "continues")
        log.info(
            f"generation {generation}: {players.name} {Role.exploiter.value} check: {rate:.0%} against "
            f"{target.name} (exploited at {threshold:.0%}), run {runs} since its reset: {outcome}"
        )

    def _mixRate(self, generation: int, players: Population, target: Player) -> float:
        """How often the population's Nash mix at the start of the generation
        beats `target`: only those pairs need to have played."""
        mix = self.roster.startMix(generation)
        own = [p for p in self.registry.players.all(players) if inMix(mix.get(p.id, 0.0))]
        return 1.0 - MetaGame.of(own, [target], self.registry.matches.all()).payoff(target, mix)

    def _leagueExploiterJob(self, slot: LearnerSlot) -> LeagueRunJob:
        """The population's league exploiter: trains against the opponents' Nash mix."""
        players = slot.population
        parent, init = self._exploiterStart(players, Role.leagueExploiter)
        nash = self.roster.startMix(slot.generation)
        opponents = self.registry.players.all(self._opponents(players))
        mix = OpponentMix(opponents, {o.id: nash.get(o.id, 0.0) for o in opponents})
        return self._job(self._start(slot, parent, init, mix), mix, "nash-mix")

    def _judgeLeagueExploiter(self, slot: LearnerSlot):
        """Once trained, the league exploiter's snapshot joins, and the learner
        resets with `leagueResetChance` (a seeded draw, recorded)."""
        response = self.roster.response(slot)
        verdict = self.registry.generations.verdict(response.id)
        if verdict is None or verdict.joins is None:
            index = self._populationIndex(slot.population)
            draw = random.Random(self.config.seed * 1_000_003 + 2 * slot.generation + index)
            resets = draw.random() < self.config.leagueResetChance
            self.registry.generations.recordJudgement(response.id, joins=True, resets=resets)
            log.info(
                f"generation {slot.generation}: {slot.population.name} {Role.leagueExploiter.value} "
                + ("resets to the base network" if resets else "continues")
            )
        self.roster.join(slot)

    # ---------- runs ----------

    def _exploiterStart(self, players: Population, role: Role) -> tuple[Player | None, str]:
        """Where an exploiter's next run starts: its last run's end, unless that
        run reset it (or it has none yet): then the base network."""
        last = self.registry.generations.lastRun(players, role)
        if last is None or self.registry.generations.resets(last):
            return None, self.roster.base(players)
        parent = self.registry.players.player(last.championId) if last.championId is not None else None
        return parent, self._pathOfRun(last)

    def _newMain(self, generation: int, players: Population) -> Player:
        """The population's main snapshot from this generation."""
        response = self.roster.response(LearnerSlot(generation, players, Role.main))
        return self.registry.players.player(self._championId(response))

    def _start(self, slot: LearnerSlot, parent: Player | None, init: str, mix: OpponentMix) -> BestResponse:
        """A new training run on record (an interrupted one starts over)."""
        log.info(
            f"generation {slot.generation}: {slot.population.name} {slot.role.value} "
            f"from {parent.name if parent else init} "
            f"against " + ", ".join(f"{o.name} {mix.weights[o.id]:.0%}" for o in mix.members())
        )
        return self.registry.generations.startRun(
            LearnerSlot(slot.generation, slot.population, slot.role),
            parent.id if parent else None,
            init,
            {o.id: mix.weights[o.id] for o in mix.members()},
        )

    def _job(self, response: BestResponse, mix: OpponentMix, against: str) -> LeagueRunJob:
        """The run to do: its learner against the mix's members, one drawn per game by weight."""
        players, role, generation = population(self.game, response.population), response.role, response.generationId
        members = mix.members()
        return LeagueRunJob(
            responseId=response.id,
            config=self._trainConfig(LearnerSlot(generation, players, role), response.init, against),
            opponentSpecs=tuple(o.spec for o in members),
            weights=tuple(mix.weights[o.id] for o in members),
            runPrefix=f"league-{self.config.name}-g{generation}{role.runSuffix}",
            checkpoints=self.config.runsFolder,
            generation=generation,
            role=role,
        )

    def _trainAll(self, jobs: list[LeagueRunJob]):
        """Train the runs side by side, recording each as it finishes: its
        snapshot is the network at the end of the run (the run evaluates
        nothing itself: its verdict comes after, RunJudge)."""
        trained = parallel_runs.trainJobs(self.game, jobs, self.config.parallelRuns, self.trainer, self.makePolicy)
        for job, result in trained:
            self.registry.generations.finishRun(job.responseId, FinishedRun(result.run, portable(result.last)))
            log.info(
                f"generation {job.generation}: {job.config.population.name} {job.role.value} {result.run} trained "
                f"({result.seconds / 60:.0f} minutes)"
            )

    def _trainConfig(self, slot: LearnerSlot, init: str, against: str) -> TrainConfig:
        """A league run: whole games, the whole budget (a main's own), from
        `init`, with no evaluation of its own (the league judges it after)."""
        c = self.config
        seed = c.seed + 6 * slot.generation + 2 * list(Role).index(slot.role) + self._populationIndex(slot.population)
        table = c.of(slot.population)
        budget = table.mainBudget if slot.role == Role.main else table.exploiterBudget
        return TrainConfig(
            population=slot.population,
            opponentLabel=against,
            episode=self.game.episodes[-1],
            fullBudget=True,
            decisions=budget,
            epoch=budget,
            envs=c.envs,
            evalEpisodes=0,
            seed=seed,
            rewards=self.game.defaultRewards(),  # on the run's record
            init=init,
            ppo=table.ppo,
        )

    # ---------- helpers ----------

    def _populationIndex(self, players: Population) -> int:
        """The population's place in the game's order, which a run's seed and a reset draw count in."""
        return self.populations.index(players)

    def _opponents(self, players: Population) -> Population:
        """Whom the population trains and is rated against (itself in a symmetric game)."""
        return players.opponents(self.game)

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
            raise ValueError(f"run {run.run} hasn't joined the league")
        return run.championId
