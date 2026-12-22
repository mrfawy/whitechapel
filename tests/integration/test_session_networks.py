"""Play sessions with a network seat (doc/rl-review.md R12): play's own
tests use bots only, without agents."""

from whitechapel.agents import makePolicy
from whitechapel.agents.checkpoint import Checkpoint
from whitechapel.agents.networks import NetworkSpec
from whitechapel.agents.trained_policy import TrainedPolicy
from whitechapel.core.population import populationOf
from whitechapel.core.testing.present import present
from whitechapel.env.commands.game_commands import NightSetup
from whitechapel.env.commands.jack_commands import ReportJackMove
from whitechapel.env.commands.police_commands import MovePolice
from whitechapel.env.components.track.move_kind import MoveKind
from whitechapel.env.rl.side import Side
from whitechapel.env.rl.whitechapel_game import WhitechapelGame
from whitechapel.play import Seating, Session

GAME = WhitechapelGame()


def legalSetup(session: Session) -> NightSetup:
    rules = present(session.setupRules())
    prior = rules.priorPolice()
    hideout = rules.hideouts()[0] if rules.needsHideout() else None
    return NightSetup(
        police=tuple(prior or rules.policeCrossings()[:5]),
        murders=tuple(rules.murderSpots()[: rules.murderCount()]),
        timeOfCrime=3,
        hideout=hideout,
    )


def moves(session: Session) -> list[MovePolice]:
    return [c for c in session.options() if isinstance(c, MovePolice)]


def policeCheckpoint(tmp_path) -> str:
    path = tmp_path / "police" / "last.pt"
    police = populationOf(GAME, Side.police)
    Checkpoint.new(GAME, police, NetworkSpec.of("gnn", hidden=8, layers=1), {"run": "police"}).save(path)
    return str(path)


def test_greedy_trained_policies_take_their_likeliest_move(tmp_path):
    checkpoint = policeCheckpoint(tmp_path)
    sampling = makePolicy(GAME, Side.police, checkpoint)
    assert isinstance(sampling, TrainedPolicy) and not sampling.greedy
    s = Session(
        Seating.watch(makePolicy(GAME, Side.jack, "evasive"), makePolicy(GAME, Side.police, checkpoint, greedy=True)),
        seed=3,
    )
    police = s.policies[Side.police]
    assert isinstance(police, TrainedPolicy) and police.greedy
    s.step()  # Jack's move
    for _ in range(5):  # the officers move
        assert s.sideToMove == Side.police
        best = s.view.legalCommands()[int(police.probabilities(s.view).argmax())]
        assert s.step() == best


def test_a_network_suggests_its_top_moves(tmp_path):
    net = Session(Seating.assistPolice(makePolicy(GAME, Side.police, policeCheckpoint(tmp_path))))
    net.setup(legalSetup(net))
    net.play(ReportJackMove(MoveKind.normal))
    tips = net.suggestions(k=3)
    assert len(tips) == 3 and all(t.command in net.options() for t in tips)
    probabilities = [t.probability for t in tips if t.probability is not None]
    assert len(probabilities) == 3 and probabilities == sorted(probabilities, reverse=True)
    assert 0 < sum(probabilities) <= 1 + 1e-9 and tips[0].label.startswith("Officer 1")


def test_suggestions_follow_an_undo(tmp_path):
    checkpoint = policeCheckpoint(tmp_path)

    def upToOfficerTwo(firstMove: int) -> Session:
        s = Session(Seating.assistPolice(makePolicy(GAME, Side.police, checkpoint)), seed=4)
        s.setup(legalSetup(s))
        s.play(ReportJackMove(MoveKind.normal))
        s.play(moves(s)[firstMove])
        return s

    s = upToOfficerTwo(0)
    s.suggestions()  # asked for officer 2 after officer 1's first move
    s.undo()
    s.play(moves(s)[1])
    tips = [(t.label, t.probability) for t in s.suggestions()]
    assert tips == [(t.label, t.probability) for t in upToOfficerTwo(1).suggestions()]
