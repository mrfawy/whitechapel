import json
from collections.abc import Sequence
from dataclasses import dataclass

from thoth.agents.checkpoint import Checkpoint
from thoth.agents.paths import checkpointPath
from thoth.agents.spec import isCheckpoint
from thoth.core.fingerprint import fingerprint
from thoth.core.game import Game
from thoth.core.metrics import WIN
from thoth.core.seats import playsAs, populationOf
from thoth.core.side import Side
from thoth.core.turn_based_env import SEEDS
from thoth.train.benchmark.active_mix import ActiveMix
from thoth.train.benchmark.benchmark import Benchmark
from thoth.train.benchmark.benchmark_score import BenchmarkScore
from thoth.train.benchmark.benchmark_store import BenchmarkStore, Matches
from thoth.train.benchmark.contestant import Contestant, specName
from thoth.train.benchmark.result_table import Pair
from thoth.train.evaluation_matches import EvaluationMatches
from thoth.train.matches import matches
from thoth.train.matches.match_player import MatchPlayer
from thoth.train.train_config import TrainConfig
from thoth.train.weighted_opponent import WeightedOpponent
from thoth.train.win_record import WinRecord

HEX = 16  # a fingerprint's base

Played = list[tuple[WeightedOpponent, WinRecord]]  # an agent's games against each opponent


@dataclass(frozen=True)
class BenchmarkRuler:
    """Agents measured on a game's benchmark, against its latest version's
    mix: an agent (a checkpoint, or a bot by name) plays its side against its
    rival population's members of weight, `games` games shared by weight
    (from both seats in a symmetric game), as a run's evaluation plays its
    eval opponents (EvaluationMatches), in `workers` processes. Every match it
    plays goes into the store: a measurement's, and the members' own
    (`completeVersion`). No verdicts beyond the score's own: the score, per
    member and in its mean with its noise, is what decisions are made from.

    An agent is measured once per version, and its measurement kept in the
    store; a promotion makes a new version, against which it is measured
    again when next asked. Every batch of games is on seeds of its own,
    drawn from the benchmark's seed and what it is, so no game is played twice."""

    game: Game
    store: BenchmarkStore
    workers: int = TrainConfig.envs
    playMatches: MatchPlayer = matches.playJobs

    @property
    def benchmark(self) -> Benchmark:
        return self.store.benchmark

    @property
    def mix(self) -> ActiveMix:
        """The latest version's mix, as the store holds it now."""
        return ActiveMix.of(self.game, self.store)

    def completeVersion(self) -> None:
        """The latest version's members' missing matches played, and its mix solved (once)."""
        mix = self.mix
        if mix.solved:
            return
        for player, opponents in _byPlayer(mix.missingPairs()).items():
            side = self.game.side(player.side)
            short = [self.benchmark.games - mix.table.record(player, opponent).games for opponent in opponents]
            pool = tuple(WeightedOpponent(o.agent, games) for o, games in zip(opponents, short, strict=True))
            seed = seedOf(self.benchmark.seed, "members", player.record(), [o.agent for o in opponents], short)
            self.store.addMatches(
                player, self._against(player, self._played(player.agent, side, pool, sum(short), seed))
            )
        mixes, value = self.mix.equilibrium()
        self.store.solve(mix.version, mixes, value)

    def score(self, agent: str, side: Side) -> BenchmarkScore:
        """The agent's score as `side` against the latest version's mix: kept from before, or measured now and kept."""
        cached = self.cached(agent, side)
        return cached if cached is not None else self.measured(agent, side)

    def cached(self, agent: str, side: Side) -> BenchmarkScore | None:
        """The agent's score as `side` if it has been measured against this version; None if not."""
        mix = self.mix
        kept = self.store.measurement(side.value, specName(agent), mix.version)
        if kept is None:
            return None
        records = dict(kept)
        played = [(opponent, records.get(opponent.spec, WinRecord(0, 0))) for opponent in mix.opponents(side)]
        return self._score(mix, agent, side, played)

    def measured(self, agent: str, side: Side) -> BenchmarkScore:
        """The agent's games as `side` against its rival's mix, played now and kept."""
        if isCheckpoint(agent):
            self._checkSide(agent, side)
        mix, name = self.mix, specName(agent)
        seed = seedOf(self.benchmark.seed, "measured", side.value, name, mix.version)
        played = self._played(agent, side, mix.opponents(side), self.benchmark.games, seed)
        player = Contestant(populationOf(self.game, side).value, name)
        self.store.addMeasurement(side.value, player, mix.version, self._against(player, played))
        return self._score(mix, agent, side, played)

    def _score(self, mix: ActiveMix, agent: str, side: Side, played: Played) -> BenchmarkScore:
        return BenchmarkScore(
            specName(agent),
            side.value,
            mix.version,
            {opponent.label: record for opponent, record in played},
            {opponent.label: opponent.weight for opponent, _ in played},
            mix.bar(side),
            self._trainedAgainst(agent, tuple(opponent for opponent, _ in played)),
        )

    def _played(self, agent: str, side: Side, pool: tuple[WeightedOpponent, ...], games: int, seed: int) -> Played:
        """`agent`'s games as `side` against the pool's members, `games` shared by weight, from `seed`."""
        config = TrainConfig(
            side=side,
            trainingOpponents=pool,
            evalOpponents=pool,
            evalGames=games,
            seed=seed,
            envs=self.workers,
            telemetry=False,
        )
        evaluation = EvaluationMatches(self.game, config, self.benchmark.episodeOf(self.game), self.playMatches)
        played = evaluation.played(agent, traced=False)
        return [(opponent, tally.record(WIN, side)) for opponent, tally in zip(pool, played.tallies, strict=True)]

    def _against(self, player: Contestant, played: Played) -> Matches:
        """The player's games, against members of its rival population."""
        rival = self.mix.rivalPopulation(self.game.side(player.side)).value
        return [(Contestant(rival, opponent.spec), record) for opponent, record in played]

    def _checkSide(self, agent: str, side: Side) -> None:
        trained = Checkpoint.load(checkpointPath(agent)).side
        if not playsAs(self.game, trained, side):
            raise ValueError(f"{agent} plays {trained}, not {side.value}")

    @staticmethod
    def _trainedAgainst(agent: str, pool: Sequence[WeightedOpponent]) -> tuple[str, ...]:
        """The mix's members the agent trained against, by label (from its
        checkpoint's record; a bot: none)."""
        if not isCheckpoint(agent):
            return ()
        record = Checkpoint.load(checkpointPath(agent)).meta.get("config", {})
        trained = {specName(opponent["spec"]) for opponent in record.get("trainingOpponents", [])}
        return tuple(member.label for member in pool if specName(member.spec) in trained)


def _byPlayer(pairs: list[Pair]) -> dict[Contestant, list[Contestant]]:
    """Each player's missing opponents, in the pairs' order."""
    grouped: dict[Contestant, list[Contestant]] = {}
    for player, opponent in pairs:
        grouped.setdefault(player, []).append(opponent)
    return grouped


def seedOf(*what: object) -> int:
    """A batch of games' first seed, drawn from what the batch is: another batch, other seeds."""
    return int(fingerprint(json.dumps(what)), HEX) % SEEDS
