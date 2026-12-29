import functools
import logging
import random
from dataclasses import replace

from thoth import agents
from thoth.agents.paths import portable
from thoth.core.game import Game
from thoth.core.seats import populations, rivalOf
from thoth.core.side import Side
from thoth.train import parallel_runs, paths
from thoth.train.league.deployment import export
from thoth.train.league.exploitation import exploited, struggling
from thoth.train.league.finished_run import FinishedRun
from thoth.train.league.league_config import LeagueConfig
from thoth.train.league.league_curves import LeagueCurves
from thoth.train.league.league_run_job import LeagueRunJob
from thoth.train.league.league_workers import LeagueWorkers
from thoth.train.league.learner_slot import LearnerSlot
from thoth.train.league.match_totals import EVEN, MatchTotals
from thoth.train.league.matchmaker import Matchmaker
from thoth.train.league.mixes import (
    cappedWeights,
    curriculumWeights,
    exploiterMix,
    hardWeights,
    mainMix,
    verificationWeights,
)
from thoth.train.league.models import BestResponse, Generation, Milestone, Player, PlayerKind, Role
from thoth.train.league.opponent_mix import OpponentMix
from thoth.train.league.own_metric import metricHits
from thoth.train.league.population import Population
from thoth.train.league.progress import stalling
from thoth.train.league.progress_plots import writeReport
from thoth.train.league.registry import Registry
from thoth.train.league.run_match_result import RunMatchResult
from thoth.train.league.standings import standings
from thoth.train.policy_maker import PolicyMaker
from thoth.train.stop_flag import StopFlag
from thoth.train.train_config import TrainConfig
from thoth.train.train_result import TrainResult
from thoth.train.weighted_opponent import WeightedOpponent
from thoth.train.win_record import WinRecord

log = logging.getLogger(__name__)


class League:
    """The self-play league: AlphaStar's (Vinyals et al. 2019), per side its
    three learners, a main, a main exploiter and a league exploiter, trained
    against opponents by its rules (prioritized fictitious self-play, PFSP:
    each opponent weighted by how hard it is for the learner, from its win
    rate against it).

    The population: the scripted bots of both sides, any imported networks,
    and every snapshot that joined; a player never leaves it. Every pair of
    players plays a match, and the table of their results rates every player
    by the framework's one rating (league_ratings.py: the benchmark's,
    Bradley-Terry on Elo's scale). Every learner starts from its side's base
    (a checkpoint, or a new network of its shape: LeagueSide), and every reset
    returns to it. A learner's PFSP draws from the players of the earlier
    generations (and the pools): those that join during a generation wait for
    the next, so its opponents don't depend on which runs ended first.

    Each generation:
      1. mains: per side, the main continues from its latest snapshot (it never
         resets) against the other side's current main (35%), the other
         side's players by PFSP (50%), (1 - x)² by its win rate x against
         each, and the past mains and main exploiters it does worse against
         than its mean win rate (15%); both snapshots join, their runs' last
         evaluations their matches
      2. main exploiters: per side, a probe against the other side's new main,
         a run against it (with a curriculum of past mains while it
         struggles), and a check, its run's last evaluation against the main:
         the snapshot joins once it has exploited the main (measured against
         what its own side's players already win against that main) or after
         `exploiterTimeout` runs, and then the learner resets; otherwise it
         continues next generation
      3. league exploiters: per side, a run against the other side's players
         by PFSP, min(0.5, 1 - x) by its win rate x against each; the snapshot
         joins, and the learner resets with `leagueResetChance`
      4. each main plays its fixed pool up to `poolGames` games a pair, its
         run's games included
      5. each side's benchmark (its config's, measured against and never a
         player) plays every player of the other side it hasn't met, `poolGames`
         games each: rated with the players, the ceiling the side is measured
         against
      6. the results so far: the deployment pick (the main hardest to beat)
         to deploy/ and, with `progressPlots`, the report (plots, summary and
         standings) to report/
    Each side has its own budgets, a main's and an exploiter's run: a side
    whose task is harder can get more, and a budget of 0 freezes a side (its
    runs happen and are evaluated as every run is, but its weights never change).
    The runs of a step don't depend on each other, so they train side by side
    (`parallelRuns` at a time): the two mains, then all four exploiters, the
    main exploiters' probes before their runs and their checks (their runs'
    last evaluations) after. A run's last evaluation is its snapshot's matches.
    A snapshot is the network at the end of its training run. Every step is
    recorded in the registry (each run, probe, check and reset decision), so
    the league resumes after a crash and makes the same decisions.

    In a symmetric game (`Game.symmetric`, core/seats.py) there is one
    population, of the game's first seat, whose players play either seat: its
    one main, main exploiter and league exploiter train against that same
    population (self-play: "the other side's" is its own), its table is the
    population against itself, and its deployment pick is one player. A
    two-sided game keeps a population per side.

    The league plays `game`: its first side is the table's rows and its whole
    game is every run's and match's episode. The registry is the caller's to
    open and close. Its players and their table are its Population, its
    evaluation matches its Matchmaker; the trainer, the match player and the
    policy maker (LeagueWorkers) are the real ones unless a test hands in others.
    """

    def __init__(self, config: LeagueConfig, registry: Registry, game: Game, workers: LeagueWorkers | None = None):
        workers = workers or LeagueWorkers()
        self.config, self.registry, self.game = config, registry, game
        self.first = game.sides[0]
        self.populations = populations(game)  # both sides, or a symmetric game's one (core/seats.py)
        self.trainer = workers.trainer
        self.makePolicy: PolicyMaker = workers.makePolicy or functools.partial(agents.makePolicy, game)
        self.population = Population(config, registry, game, self.makePolicy)
        self.matchmaker = Matchmaker(config, registry, game, workers.playMatches)

    def run(self, generations: int = 0):
        """Run `generations` generations, or with 0 until it stalls (its
        verdict over its last generations, progress.stalling: no side's newest
        mains rate above its older ones and no side's main exploiters win less against its main),
        from each side's base; a raised stop flag in the league's folder
        (train/stop_flag.py) ends it after the generation under way."""
        self.population.addBases()
        self.bootstrap()
        stop = StopFlag(self.config.folder)
        folder = paths.TB_LOGS / f"league-{self.config.name}"
        with LeagueCurves(self.game, folder, self.config.worstCaseGames, plots=self.config.progressPlots) as curves:
            done = 0
            while not stop.raised and not self.ended(done, generations):
                self.generation(curves)
                done += 1

    def ended(self, done: int, generations: int) -> bool:
        """Whether the league has run its length: `generations` of them this
        run, or with 0 until its verdict is that it stalls."""
        if generations:
            return done >= generations
        if not stalling(self.game, self.registry):
            return False
        log.info(f"league {self.config.name}: stalling, it stops")
        return True

    def bootstrap(self):
        """Fill a new registry: each side's pool and a match between every pair.
        Resumable: an interrupted bootstrap adds what's missing and plays only
        the pairs that haven't met. A started league keeps its population: a
        pool changed later doesn't change it."""
        if self.registry.generations.passed(Milestone.bootstrapped):
            return
        self.population.addPools()
        rival = self._rival(self.first)
        log.info(f"bootstrap: a match between every {self.first.value} and every {rival.value} player")
        self.matchmaker.playMissing()
        self.registry.generations.mark(Milestone.bootstrapped)
        log.info(standings(self.registry, self.populations, self.config.worstCaseGames))

    # ---------- generations ----------

    def generation(self, curves: LeagueCurves):
        """One generation, from wherever an interrupted one stopped; its curves to `curves`."""
        generation = self.registry.generations.open()
        self._trainMains(generation)
        roles = self._exploiterRoles()
        self._trainAll([self._exploiterJob(slot) for slot in self._untrained(generation, roles)])
        for role in roles:
            for side in self.populations:
                self._judge(LearnerSlot(generation.id, side, role))
        self.matchmaker.playPool()
        self._finish(generation, curves)

    def _trainMains(self, generation: Generation):
        """Both mains, then both join. The snapshots join only once both mains are
        trained, so while a main is left to train the table is the one the
        generation started with (even after a crash)."""
        self._trainAll([self._mainJob(slot) for slot in self._untrained(generation, [Role.main])])
        for side in self.populations:
            self.population.join(LearnerSlot(generation.id, side, Role.main))

    def _exploiterRoles(self) -> list[Role]:
        """The exploiters the config turns on."""
        on = ((Role.exploiter, self.config.mainExploiters), (Role.leagueExploiter, self.config.leagueExploiters))
        return [role for role, enabled in on if enabled]

    def _untrained(self, generation: Generation, roles: list[Role]) -> list[LearnerSlot]:
        """The slots of these roles, both sides each, whose run isn't on record yet."""
        slots = [LearnerSlot(generation.id, side, role) for role in roles for side in self.populations]
        return [slot for slot in slots if not self._trained(slot)]

    def _finish(self, generation: Generation, curves: LeagueCurves):
        """The generation's last steps: the benchmarks, its record and its results."""
        self.matchmaker.playBenchmarks()
        self.registry.generations.finish(generation.id)
        log.info(f"generation {generation.id} done")
        log.info(standings(self.registry, self.populations, self.config.worstCaseGames))
        curves.record(self.registry, generation.id)
        self._results()

    def _results(self):
        """What a person looks at while the league runs: each side's deployment
        pick, and the report, rewritten every generation."""
        log.info(export(self.registry, self.populations, self.config.deployFolder, self.config.worstCaseGames))
        if self.config.progressPlots:
            writeReport(self.game, self.registry, self.config.reportFolder, self.config.worstCaseGames)
            log.info(f"report: {self.config.reportFolder}")

    def _trained(self, slot: LearnerSlot) -> bool:
        response = self.registry.generations.response(slot.generation, slot.side, slot.role)
        return response is not None and response.run is not None

    # ---------- the main ----------

    def _mainJob(self, slot: LearnerSlot) -> LeagueRunJob:
        """The side's main: from its latest snapshot (the base network at first),
        against the other side's current main, the other side's players by how
        hard each is for it, and the past mains and main exploiters it does
        worse against than its mean win rate."""
        side = slot.side
        parent = self.registry.population.latestChampion(side, Role.main)
        init = self._pathOf(parent) if parent is not None else self.population.base(side)
        opponents = self.registry.population.players(self._rival(side))
        otherMain = self.registry.population.latestChampion(self._rival(side), Role.main)
        verification = self._verification(parent, opponents, otherMain) if parent is not None else {}
        weights = mainMix(
            otherMain.id if otherMain is not None else None,
            hardWeights(self._rates(parent, slot)),
            verification,
            self.config,
        )
        mix = OpponentMix(opponents, weights)
        return self._job(self._start(slot, parent, init, mix), mix, "league-mix")

    def _verification(self, parent: Player, opponents: list[Player], otherMain: Player | None) -> dict[int, float]:
        """The main's verification opponents: the past mains and main exploiters
        (not the other side's current main) it does worse against than its
        mean win rate against the other side's players."""
        totals = MatchTotals(self.registry.matches.all())
        rates = {o.id: rate for o in opponents if (rate := totals.rate(parent.id, o.id)) is not None}
        pastMains = [
            o
            for o in opponents
            if o.role in (Role.main, Role.exploiter) and (otherMain is None or o.id != otherMain.id)
        ]
        if not rates:
            return {}
        mean = sum(rates.values()) / len(rates)
        return verificationWeights(mean, {o.id: rates[o.id] for o in pastMains if o.id in rates})

    # ---------- the exploiters ----------

    def _exploiterJob(self, slot: LearnerSlot) -> LeagueRunJob:
        return self._mainExploiterJob(slot) if slot.role == Role.exploiter else self._leagueExploiterJob(slot)

    def _judge(self, slot: LearnerSlot):
        if slot.role == Role.exploiter:
            self._judgeMainExploiter(slot)
        else:
            self._judgeLeagueExploiter(slot)

    def _judgeMainExploiter(self, slot: LearnerSlot):
        """Once the side's main exploiter has trained against the other side's
        new main, its check (its run's last evaluation) decides whether its snapshot
        joins (and it resets)."""
        response = self.population.response(slot)
        verdict = self.registry.generations.verdict(response.id)
        if verdict is None or verdict.joins is None:
            self._checkMainExploiter(slot, response)
            verdict = self.registry.generations.verdict(response.id)
        if verdict is not None and verdict.joins:
            self.population.join(slot)

    def _mainExploiterJob(self, slot: LearnerSlot) -> LeagueRunJob:
        """Probe the target main from where the exploiter starts; while it
        struggles, part of its games go to past mains it has a chance against."""
        side = slot.side
        parent, init = self._exploiterStart(side, Role.exploiter)
        target = self._newMain(slot.generation, self._rival(side))
        sideRate = self._sideRate(side, target)
        opponents = self.registry.population.players(self._rival(side))
        probe = self.matchmaker.probes(slot.generation, side, init, [target])[target.id]
        curriculum: dict[int, float] = {}
        if struggling(probe, sideRate, self.config.struggleShare):
            pastMains = [
                o
                for o in opponents
                if o.kind == PlayerKind.network and o.role in (Role.main, None) and o.id != target.id
            ]
            curriculum = curriculumWeights(self.matchmaker.probes(slot.generation, side, init, pastMains))
        log.info(
            f"generation {slot.generation}: {side.value} {Role.exploiter.value} probe: {probe:.0%} against "
            f"{target.name}, its side's players {sideRate:.0%}" + (", with a curriculum" if curriculum else "")
        )
        mix = OpponentMix(opponents, exploiterMix(target.id, curriculum, self.config.curriculumShare))
        response = self._start(slot, parent, init, mix)
        self.registry.generations.recordProbe(
            response.id, sideRate=sideRate, probeRate=probe, curriculum=bool(curriculum)
        )
        return self._job(response, mix, "main")

    def _checkMainExploiter(self, slot: LearnerSlot, response: BestResponse):
        """The check: the run's last evaluation games against the target main
        (most of its games are against it). The snapshot joins if it has
        exploited the main or its timeout has run out, and then it resets."""
        side, generation = slot.side, slot.generation
        target = self._newMain(generation, self._rival(side))
        verdict = self.registry.generations.verdict(response.id)
        sideRate = verdict.sideRate if verdict is not None and verdict.sideRate is not None else None
        if sideRate is None:
            sideRate = self._sideRate(side, target)
        rate = self.registry.generations.runRecord(response.id, target.id).rate
        hit = exploited(rate, sideRate, self.config.exploitGap)
        runs = self.registry.generations.runsSinceReset(side, Role.exploiter, generation)
        joins = hit or runs >= self.config.exploiterTimeout
        self.registry.generations.recordJudgement(response.id, joins=joins, resets=joins, checkRate=rate, exploited=hit)
        threshold = sideRate + self.config.exploitGap * (1.0 - sideRate)
        outcome = "exploited it" if hit else ("timed out" if joins else "continues")
        log.info(
            f"generation {generation}: {side.value} {Role.exploiter.value} check: {rate:.0%} against "
            f"{target.name} (exploited at {threshold:.0%}), run {runs} since its reset: {outcome}"
        )

    def _sideRate(self, side: Side, target: Player) -> float:
        """How often `side`'s players beat `target`, the other side's new main,
        over all its games against them (its run's last evaluation, the
        players it found hardest weighted most; an even game before any):
        what a main exploiter is measured against, so that its thresholds hold
        in a lopsided game too."""
        totals = MatchTotals(self.registry.matches.all())
        record = sum(
            (totals.record(p.id, target.id) for p in self.registry.population.players(side) if p.id != target.id),
            WinRecord(0, 0),
        )
        return record.rate if record.games else EVEN

    def _leagueExploiterJob(self, slot: LearnerSlot) -> LeagueRunJob:
        """The side's league exploiter: trains against the other side's players,
        every one it doesn't mostly beat alike."""
        side = slot.side
        parent, init = self._exploiterStart(side, Role.leagueExploiter)
        opponents = self.registry.population.players(self._rival(side))
        mix = OpponentMix(opponents, cappedWeights(self._rates(parent, slot)))
        return self._job(self._start(slot, parent, init, mix), mix, "league-mix")

    def _rates(self, learner: Player | None, slot: LearnerSlot) -> dict[int, float]:
        """The learner's win rate against each of the other side's players the
        generation started with, its PFSP's candidates (an even game for a pair
        that hasn't met, or no learner yet, as AlphaStar's): the players that
        join during the generation wait for the next, so a learner's opponents
        don't depend on which runs ended first (even after a crash)."""
        totals = MatchTotals(self.registry.matches.all())
        rival = self.registry.population.players(self._rival(slot.side))
        return {o.id: _rateOrEven(totals, learner, o) for o in rival if _before(o, slot.generation)}

    def _judgeLeagueExploiter(self, slot: LearnerSlot):
        """Once trained, the league exploiter's snapshot joins, and the learner
        resets with `leagueResetChance` (a seeded draw, recorded)."""
        response = self.population.response(slot)
        verdict = self.registry.generations.verdict(response.id)
        if verdict is None or verdict.joins is None:
            draw = random.Random(self.config.seed * 1_000_003 + 2 * slot.generation + self._sideIndex(slot.side))
            resets = draw.random() < self.config.leagueResetChance
            self.registry.generations.recordJudgement(response.id, joins=True, resets=resets)
            log.info(
                f"generation {slot.generation}: {slot.side.value} {Role.leagueExploiter.value} "
                + ("resets to the base network" if resets else "continues")
            )
        self.population.join(slot)

    # ---------- runs ----------

    def _exploiterStart(self, side: Side, role: Role) -> tuple[Player | None, str]:
        """Where an exploiter's next run starts: its last run's end, unless that
        run reset it (or it has none yet): then the base network."""
        last = self.registry.generations.lastRun(side, role)
        if last is None or self.registry.generations.resets(last):
            return None, self.population.base(side)
        parent = self.registry.population.player(last.championId) if last.championId is not None else None
        return parent, self._pathOfRun(last)

    def _newMain(self, generation: int, side: Side) -> Player:
        """The side's main snapshot from this generation."""
        response = self.population.response(LearnerSlot(generation, side, Role.main))
        return self.registry.population.player(self._championId(response))

    def _start(self, slot: LearnerSlot, parent: Player | None, init: str, mix: OpponentMix) -> BestResponse:
        """A new training run on record (an interrupted one starts over)."""
        log.info(
            f"generation {slot.generation}: {slot.side.value} {slot.role.value} from {parent.name if parent else init} "
            f"against " + ", ".join(f"{o.name} {mix.weights[o.id]:.0%}" for o in mix.members())
        )
        return self.registry.generations.startRun(
            LearnerSlot(slot.generation, slot.side, slot.role), parent.id if parent else None, init
        )

    def _job(self, response: BestResponse, mix: OpponentMix, against: str) -> LeagueRunJob:
        """The run to do: its learner against the mix's members, one drawn per game
        by weight, and evaluated against them."""
        side, role, generation = self.game.side(response.side), response.role, response.generationId
        config = self._trainConfig(LearnerSlot(generation, side, role), response.init, against)
        return LeagueRunJob(
            responseId=response.id,
            config=replace(
                config,
                trainingOpponents=tuple(WeightedOpponent(o.spec, mix.weights[o.id]) for o in mix.members()),
                runLabel=f"league-{self.config.name}-g{generation}{role.runSuffix}",
            ),
            checkpoints=self.config.runsFolder,
            generation=generation,
            role=role,
            opponentIds=tuple(o.id for o in mix.members()),
        )

    def _trainAll(self, jobs: list[LeagueRunJob]):
        """Train the runs side by side, recording each as it finishes."""
        trained = parallel_runs.trainJobs(self.game, jobs, self.config.parallelRuns, self.trainer)
        for job, result in trained:
            # the snapshot is the network at the end of the run: the run's "best"
            # checkpoint can be its untrained start (the first evaluation), and the
            # best of several noisy evaluations favours a lucky one
            finished = FinishedRun(
                result.run, portable(result.last), result.lastRate, result.randomRate, self._runMatches(job, result)
            )
            self.registry.generations.finishRun(job.responseId, finished)
            log.info(
                f"generation {job.generation}: {job.config.side.value} {job.role.value} {result.run}: "
                f"{result.lastRate:.0%} against its opponents at the end (best {result.bestRate:.0%}, "
                f"random {result.randomRate:.0%})"
            )

    def _runMatches(self, job: LeagueRunJob, result: TrainResult) -> tuple[RunMatchResult, ...]:
        """The run's last evaluation games against each of its opponents from
        each seat: its snapshot's games, the league's table's records."""
        return tuple(
            RunMatchResult(
                job.opponentIds[games.opponent],
                games.seat == self.first,
                games.tally.games,
                games.tally.scoreOf(self.first),
                metricHits(self.game, games.tally),
                games.seed,
            )
            for games in result.lastGames
            if games.tally.games
        )

    def _trainConfig(self, slot: LearnerSlot, start: str, against: str) -> TrainConfig:
        """A league run: PPO on whole games, the role's whole budget (a learner
        trains a fixed stretch between two snapshots), evaluated every
        `eval-every` of the side's schedule, from `start`, with the side's
        rewards and settings."""
        c = self.config
        seed = c.seed + 6 * slot.generation + 2 * list(Role).index(slot.role) + self._sideIndex(slot.side)
        table = c.side(slot.side)
        budget = table.mainBudget if slot.role == Role.main else table.exploiterBudget
        return TrainConfig(
            side=slot.side,
            opponentLabel=against,
            episode=self.game.episodes[-1],
            envs=c.envs,
            evalWorkers=c.trainEvalWorkers,
            evalGames=c.trainEval,
            telemetry=c.telemetry,  # one switch for the league: its runs' evaluations and its matches
            seed=seed,
            rewards=table.rewards or self.game.defaultRewards(),  # on the run's record
            start=start,
            ppo=table.ppo,
            schedule=replace(table.schedule, budget=budget),
            auxiliary=table.auxiliary,
        )

    # ---------- helpers ----------

    def _rival(self, side: Side) -> Side:
        """The population the side's learners train against: the other side's, or a symmetric game's own."""
        return rivalOf(self.game, side)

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


def _rateOrEven(totals: MatchTotals, learner: Player | None, opponent: Player) -> float:
    """The learner's win rate against the opponent: an even game when they haven't met or there's no learner yet."""
    rate = totals.rate(learner.id, opponent.id) if learner is not None else None
    return EVEN if rate is None else rate


def _before(player: Player, generation: int) -> bool:
    """Whether the player was in the population as `generation` started: a pool's, or an earlier generation's."""
    return player.generation is None or player.generation < generation
