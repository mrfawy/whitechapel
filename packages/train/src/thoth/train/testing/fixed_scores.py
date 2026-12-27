"""Benchmark scores fixed in its store, for tests of what is decided from
scores (who joins the benchmark's members, a study's report) without playing them."""

from thoth.core.seats import populationOf
from thoth.core.side import Side
from thoth.train.benchmark.benchmark_ruler import BenchmarkRuler
from thoth.train.benchmark.contestant import Contestant, specName
from thoth.train.win_record import WinRecord

GAMES = 400  # each member's, in a fixed score: enough to tell 10 points apart


def fixedScore(ruler: BenchmarkRuler, agent: str, side: Side, rate: float) -> str:
    """`agent`'s measurement as `side` against the latest version's mix fixed
    in the store: `rate` against every member of weight; the agent."""
    mix = ruler.mix
    rival = mix.rivalPopulation(side).value
    player = Contestant(populationOf(ruler.game, side).value, specName(agent))
    matches = [(Contestant(rival, opponent.spec), WinRecord(rate * GAMES, GAMES)) for opponent in mix.opponents(side)]
    ruler.store.addMeasurement(side.value, player, mix.version, matches)
    return agent
