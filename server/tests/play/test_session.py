"""Play sessions (doc/rl-review.md R12): watch, assist the police, assist Jack."""

import pytest

from commands.command import Command
from commands.game_commands import NightSetup
from commands.jack_commands import MoveJackNormal, ReportJackEscape, ReportJackMove
from commands.police_commands import MovePolice, PoliceArrest, PoliceSearch
from components.track.move_kind import MoveKind
from fsm.game_status import GameStatus
from play import Seat, Session
from play.labels import describe
from rl import checkpoints
from rl.env import WhitechapelEnv
from rl.networks import build
from rl.side import Side
from tests.bounded import steps


def legalSetup(session: Session, timeOfCrime: int = 3) -> NightSetup:
    rules = session.setupRules()
    prior = rules.priorPolice()
    hideout = session.game.graphFacade.getPossibleHideouts()[0] if rules.needsHideout() else None
    return NightSetup(
        police=prior or rules.policeCrossings()[:5],
        murders=rules.murderSpots()[: rules.murderCount()],
        timeOfCrime=timeOfCrime,
        hideout=hideout,
    )


def first(session: Session, kind: type):
    return next(c for c in session.options() if isinstance(c, kind))


def playPoliceTurn(session: Session, clue: bool = False):
    """The police stay put, then search (with a mirrored Jack: the given result)."""
    for _ in steps():
        if not (session.sideToMove == Side.police and not session.over):
            break
        cmd = next(
            (
                c
                for c in session.options()
                if isinstance(c, MovePolice) and c.to == session.game.trackingFacade.getPoliceLocation(c.police)
            ),
            None,
        )
        if cmd is None:
            cmd = first(session, PoliceSearch)
            if not session.jackKnown:
                cmd.clue = clue
        assert session.play(cmd) == []


def policeCheckpoint(tmp_path) -> str:
    env = WhitechapelEnv()
    actor, critic = build("gnn", Side.police, env.observation_space(Side.police), env.action_space(Side.police).n, 8, 1)
    path = tmp_path / "police" / "last.pt"
    checkpoints.save(path, Side.police, actor, critic, "gnn", 8, 1, {"run": "police"})
    return str(path)


# ---------- seats ----------


def test_a_policy_seat_needs_a_policy_and_a_mirrored_one_has_none():
    with pytest.raises(ValueError, match="needs a policy"):
        Session(Seat.policy, Seat.human)
    with pytest.raises(ValueError, match="outside the tool"):
        Session(Seat.mirrored, Seat.human, jackPolicy="evasive")


def test_the_seats_choose_how_the_engine_runs():
    assert not Session.watch("evasive", "heuristic", seed=1).game.options.setupEntered
    police = Session.assistPolice()
    assert police.game.options.setupEntered and police.game.options.jackReported and not police.jackKnown
    jack = Session.assistJack()
    assert jack.game.options.setupEntered and not jack.game.options.jackReported and jack.jackKnown


# ---------- watch ----------


def test_watch_plays_a_whole_game_by_itself():
    s = Session.watch("evasive", "heuristic", seed=1)
    assert not s.inSetup and s.seatToMove == Seat.policy
    played = s.advance()
    assert s.over and played and s.step() is None


def test_watch_is_reproducible_for_a_seed():
    def moves(seed):
        return [describe(c) for c in Session.watch("evasive", "heuristic", seed=seed).advance()]

    assert moves(5) == moves(5)


def test_step_plays_one_move_of_a_policy_seat_only():
    s = Session.watch("shortest_path", "random", seed=2)
    before = s.game.trackingFacade.moveTracker.getMovesLeft()
    assert isinstance(s.step(), Command) and s.game.trackingFacade.moveTracker.getMovesLeft() < before
    human = Session.assistPolice("heuristic")
    assert human.step() is None and human.advance() == []


# ---------- assist the police ----------


def test_assisting_the_police_starts_with_the_setup():
    s = Session.assistPolice("heuristic")
    assert s.inSetup and s.sideToMove is None and s.options() == []
    assert s.play(ReportJackMove(MoveKind.normal)) == ["nobody moves now: enter the night's setup"]
    rules = s.setupRules()
    assert not rules.needsHideout() and rules.murderCount() == 1
    bad = legalSetup(s)
    bad.police = bad.police[:4]
    assert s.setup(bad) and s.inSetup
    assert s.setup(legalSetup(s)) == [] and not s.inSetup


def test_a_mirrored_jacks_moves_are_entered_as_reports():
    s = Session.assistPolice("heuristic")
    s.setup(legalSetup(s))
    assert s.sideToMove == Side.jack and s.seatToMove == Seat.mirrored and s.suggest() == []
    assert {type(c).__name__ for c in s.options()} == {"ReportJackMove", "ReportJackEscape", "ReportJackStuck"}
    assert s.play(ReportJackMove(MoveKind.normal)) == []
    assert s.sideToMove == Side.police and s.seatToMove == Seat.human


def test_searches_against_a_mirrored_jack_need_their_result():
    s = Session.assistPolice("heuristic")
    s.setup(legalSetup(s))
    s.play(ReportJackMove(MoveKind.normal))
    for _ in steps():
        if any(isinstance(c, PoliceSearch) for c in s.options()):
            break
        stay = next(c for c in s.options() if c.to == s.game.trackingFacade.getPoliceLocation(c.police))
        s.play(stay)
    search = first(s, PoliceSearch)
    assert s.play(search) == ["say whether the search found a clue"]
    search.clue = True
    assert s.play(search) == []
    assert [c.id for c in s.game.trackingFacade.publicRecord.cluesTonight] == [search.at.id]


def test_illegal_moves_are_refused_with_a_reason():
    s = Session.assistPolice("heuristic")
    s.setup(legalSetup(s))
    s.play(ReportJackMove(MoveKind.normal))
    move = first(s, MovePolice)
    far = next(c for c in s.game.graphFacade.getAllCrossings() if all(c != o.to for o in s.options()))
    assert s.play(MovePolice(move.police, far))[0].startswith("not a legal move now")


def test_a_bot_suggests_one_move_and_a_network_its_top_moves(tmp_path):
    bot = Session.assistPolice("heuristic")
    bot.setup(legalSetup(bot))
    bot.play(ReportJackMove(MoveKind.normal))
    (tip,) = bot.suggest()
    assert tip.probability is None and any(Session._same(tip.command, c) for c in bot.options())

    net = Session.assistPolice(policeCheckpoint(tmp_path))
    net.setup(legalSetup(net))
    net.play(ReportJackMove(MoveKind.normal))
    tips = net.suggest(k=3)
    assert len(tips) == 3 and all(any(Session._same(t.command, c) for c in net.options()) for t in tips)
    assert [t.probability for t in tips] == sorted((t.probability for t in tips), reverse=True)
    assert 0 < sum(t.probability for t in tips) <= 1 + 1e-9 and tips[0].label.startswith("Officer 1")


def test_an_assisted_police_game_runs_to_jacks_escape():
    s = Session.assistPolice("heuristic")
    for night in range(4):
        assert s.setup(legalSetup(s)) == []
        if night == 2:  # the double event: the police act first
            playPoliceTurn(s)
        s.play(ReportJackMove(MoveKind.normal))
        playPoliceTurn(s)
        s.play(ReportJackEscape())
    assert s.over and s.status == GameStatus.JACK_WON


def test_a_reported_arrest_wins_for_the_police():
    s = Session.assistPolice()
    s.setup(legalSetup(s))
    s.play(ReportJackMove(MoveKind.normal))
    for _ in steps():
        if any(isinstance(c, PoliceArrest) for c in s.options()):
            break
        s.play(next(c for c in s.options() if c.to == s.game.trackingFacade.getPoliceLocation(c.police)))
    arrest = first(s, PoliceArrest)
    arrest.arrested = True
    assert s.play(arrest) == [] and s.status == GameStatus.JACK_LOST


# ---------- assist Jack ----------


def test_assisting_jack_enters_his_hideout_with_the_first_setup():
    s = Session.assistJack("evasive")
    rules = s.setupRules()
    assert rules.needsHideout()
    setup = legalSetup(s)
    assert s.setup(setup) == []
    assert s.game.trackingFacade.getJackGoal() == setup.hideout and s.jackKnown


def test_jack_gets_real_moves_and_suggestions_the_mirrored_police_are_entered():
    s = Session.assistJack("evasive")
    s.setup(legalSetup(s))
    assert s.seatToMove == Seat.human and all(hasattr(c, "to") for c in s.options())
    (tip,) = s.suggest()
    assert s.play(tip.command) == []
    assert s.sideToMove == Side.police and s.seatToMove == Seat.mirrored and s.suggest() == []
    playPoliceTurn(s)  # entered by hand; the engine answers the searches from Jack's trail
    assert s.sideToMove == Side.jack


def test_the_engine_answers_searches_from_jacks_trail():
    s = Session.assistJack()
    s.setup(legalSetup(s))
    tf = s.game.trackingFacade
    s.play(first(s, MoveJackNormal))
    for _ in steps():
        if any(isinstance(c, PoliceSearch) for c in s.options()):
            break
        s.play(next(c for c in s.options() if c.to == tf.getPoliceLocation(c.police)))
    search = first(s, PoliceSearch)
    onTrail = tf.isClue(search.at)
    assert search.clue is None and s.play(search) == []  # no result needed: the engine knows
    assert (search.at in tf.publicRecord.cluesTonight) == onTrail
    assert (search.at in tf.publicRecord.emptyTonight) == (not onTrail)


def test_labels_read_like_the_game():
    s = Session.assistPolice()
    s.setup(legalSetup(s))
    assert describe(ReportJackMove(MoveKind.coach)) == "Jack took a coach"
    s.play(ReportJackMove(MoveKind.normal))
    move = first(s, MovePolice)
    assert describe(move) == "Officer 1 moves"  # crossings have no number: they're shown on the board
    search = PoliceSearch(move.police, s.game.graphFacade.getAllSpots()[0], clue=True)
    assert describe(search) == f"Officer 1 searches spot {search.at.label}: clue"
    assert "n" not in describe(search).split()[-2]  # never an internal id
