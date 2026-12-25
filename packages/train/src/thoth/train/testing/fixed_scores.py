"""Benchmark scores fixed in their cache, for tests of what is decided from
scores (the benchmark's showdown, a study's keep rule) without playing them."""

from thoth.core.side import Side
from thoth.train.benchmark.benchmark_ruler import BenchmarkRuler
from thoth.train.benchmark.benchmark_score import BenchmarkScore
from thoth.train.win_record import WinRecord

GAMES = 400  # each member's, in a fixed score: enough to tell 10 points apart


def fixedScore(ruler: BenchmarkRuler, agent: str, side: Side, rate: float) -> str:
    """`agent`'s score as `side` on the ruler's active pool fixed in its
    cache: `rate` against every member; the agent."""
    game, pool = ruler.game, ruler.pool
    members = {member.label: WinRecord(rate * GAMES, GAMES) for member in pool.members(game, side)}
    anchors = tuple(member.label for member in ruler.benchmark.anchorsOf(game, side))
    score = BenchmarkScore(
        agent=agent,
        side=side.value,
        pool=pool.fingerprint(game, side, fresh=False),
        logRecord=pool.logRecord,
        fresh=False,
        members=members,
        anchors=anchors,
    )
    score.save(ruler.scoreFile(agent, side, fresh=False))
    return agent
