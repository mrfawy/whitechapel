"""A running league's registry, written by the old models (tests/integration/old_models/):
the league of Whitechapel resumes on the current ones."""

from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from tests.integration.old_models import OldBase, OldMatch, OldPlayer
from whitechapel.env.rl.side import Side
from whitechapel.train import paths
from whitechapel.train.league.match_result import MatchResult
from whitechapel.train.league.models import PlayerKind
from whitechapel.train.league.registry import Registry


def test_a_registry_written_by_the_old_models_opens_and_reads_the_same(tmp_path):
    """A running league's registry has the players' side as an enum and the
    matches' columns named after Jack and the police: it must resume on the new models."""
    path = paths.registryPath(tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(f"sqlite:///{path}")
    OldBase.metadata.create_all(engine)
    with Session(engine) as session:
        jack = OldPlayer(side=Side.jack, kind=PlayerKind.bot, name="evasive", games=10)
        police = OldPlayer(side=Side.police, kind=PlayerKind.network, name="run-1", path="run-1/last.pt", games=10)
        session.add_all([jack, police])
        session.flush()
        session.add(OldMatch(jackId=jack.id, policeId=police.id, games=10, jackWins=7, arrests=2, seed=101_002))
        session.commit()
        ids = (jack.id, police.id)
    engine.dispose()
    with Registry(path) as r:
        assert [(p.side, p.name) for p in r.population.players(Side.jack)] == [("jack", "evasive")]
        assert [(p.side, p.spec) for p in r.population.players(Side.police)] == [("police", "run-1/last.pt")]
        [match] = r.matches.all()
        assert (match.firstId, match.secondId, match.games, match.firstWins, match.metricHits) == (*ids, 10, 7, 2)
        assert r.matches.has(*ids) and match.seed == 101_002
        r.matches.add(MatchResult(*ids, games=4, firstWins=1, metricHits=3, seed=101_012))  # the league goes on writing
        assert r.population.player(ids[0]).games == 14
    engine = create_engine(f"sqlite:///{path}")
    with Session(engine) as session:
        old = session.scalars(select(OldMatch).order_by(OldMatch.id)).all()
        assert [(m.jackWins, m.arrests) for m in old] == [(7, 2), (1, 3)]  # in the old columns
    engine.dispose()
