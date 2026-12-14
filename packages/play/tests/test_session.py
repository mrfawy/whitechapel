"""Play sessions (doc/rl-review.md R12): watch, assist the police, assist Jack."""

import hashlib
import logging
import random
from typing import TypeVar

import numpy as np
import pytest

from whitechapel.agents import makePolicy
from whitechapel.agents.checkpoint import Checkpoint
from whitechapel.agents.networks import NetworkSpec
from whitechapel.agents.trained_policy import TrainedPolicy
from whitechapel.core.testing.bounded import steps
from whitechapel.core.testing.present import present
from whitechapel.env.commands.command import Command
from whitechapel.env.commands.game_commands import NightSetup
from whitechapel.env.commands.jack_commands import (
    MoveJackCoach,
    MoveJackNormal,
    ReportJackEscape,
    ReportJackMove,
    ReportJackStuck,
)
from whitechapel.env.commands.police_commands import MovePolice, PoliceArrest, PoliceSearch
from whitechapel.env.components.graph.board_loader import loadBoard
from whitechapel.env.components.track.actor import Actor
from whitechapel.env.components.track.actor_type import ActorType
from whitechapel.env.components.track.move_kind import MoveKind
from whitechapel.env.fsm.game_end import GameEnd
from whitechapel.env.rl.outcome import Outcome
from whitechapel.env.rl.side import Side
from whitechapel.env.rl.whitechapel_game import WhitechapelGame
from whitechapel.env.testing.replay import digest
from whitechapel.play import Seat, Session, TurnPhase
from whitechapel.play.labels import describe, outcomeLabel

GAME = WhitechapelGame()

C = TypeVar("C", bound=Command)


def legalSetup(session: Session, timeOfCrime: int = 3) -> NightSetup:
    rules = present(session.setupRules())
    prior = rules.priorPolice()
    hideout = rules.hideouts()[0] if rules.needsHideout() else None
    return NightSetup(
        police=tuple(prior or rules.policeCrossings()[:5]),
        murders=tuple(rules.murderSpots()[: rules.murderCount()]),
        timeOfCrime=timeOfCrime,
        hideout=hideout,
    )


def first(session: Session, kind: type[C]) -> C:
    return next(c for c in session.options() if isinstance(c, kind))


def moves(session: Session) -> list[MovePolice]:
    return [c for c in session.options() if isinstance(c, MovePolice)]


def stayPut(session: Session) -> MovePolice:
    """The officer whose turn it is stays where he is (always legal)."""
    positions = session.facts.policePositions
    return next(c for c in moves(session) if c.to == positions[c.police.actorType])


def playPoliceTurn(session: Session, clue: bool = False):
    """The police stay put, then search (with a mirrored Jack: the given result)."""
    for _ in steps():
        if not (session.sideToMove == Side.police and not session.over):
            break
        command = next(
            (
                c
                for c in session.options()
                if isinstance(c, MovePolice) and c.to == session.game.trackingFacade.policeLocation(c.police)
            ),
            None,
        )
        if command is None:
            command = first(session, PoliceSearch)
            if not session.jackKnown:
                command.clue = clue
        assert session.play(command) == []


def policeCheckpoint(tmp_path) -> str:
    path = tmp_path / "police" / "last.pt"
    Checkpoint.new(GAME, Side.police, NetworkSpec.of("gnn", hidden=8, layers=1), {"run": "police"}).save(path)
    return str(path)


# ---------- seats ----------


def test_a_policy_seat_needs_a_policy_and_a_mirrored_one_has_none():
    with pytest.raises(ValueError, match="needs a policy"):
        Session(Seat.policy, Seat.human)
    with pytest.raises(ValueError, match="outside the tool"):
        Session(Seat.mirrored, Seat.human, jackPolicy=makePolicy(GAME, Side.jack, "evasive"))
    with pytest.raises(ValueError, match="doesn't play jack"):
        Session(Seat.human, Seat.human, jackPolicy=makePolicy(GAME, Side.police, "random"))


def test_the_seats_choose_how_the_engine_runs():
    assert not Session.watch(
        makePolicy(GAME, Side.jack, "evasive"), makePolicy(GAME, Side.police, "heuristic"), seed=1
    ).game.mode.setupEntered
    police = Session.assistPolice()
    assert police.game.mode.setupEntered and police.game.mode.jackReported and not police.jackKnown
    jack = Session.assistJack()
    assert jack.game.mode.setupEntered and not jack.game.mode.jackReported and jack.jackKnown


# ---------- watch ----------


def test_watch_plays_a_whole_game_by_itself():
    s = Session.watch(makePolicy(GAME, Side.jack, "evasive"), makePolicy(GAME, Side.police, "heuristic"), seed=1)
    assert not s.inSetup and s.seatToMove == Seat.policy
    played = s.advance()
    assert s.over and played and s.step() is None


def test_watch_is_reproducible_for_a_seed():
    def moves(seed):
        return [
            describe(c)
            for c in Session.watch(
                makePolicy(GAME, Side.jack, "evasive"), makePolicy(GAME, Side.police, "heuristic"), seed=seed
            ).advance()
        ]

    assert moves(5) == moves(5)


def test_step_plays_one_move_of_a_policy_seat_only():
    s = Session.watch(makePolicy(GAME, Side.jack, "shortest_path"), makePolicy(GAME, Side.police, "random"), seed=2)
    before = s.game.trackingFacade.movesLeft()
    assert isinstance(s.step(), Command) and s.game.trackingFacade.movesLeft() < before
    human = Session.assistPolice(makePolicy(GAME, Side.police, "heuristic"))
    assert human.step() is None and human.advance() == []


def test_a_single_night_watch_ends_with_the_first_night():
    for seed in range(4):
        s = Session.watch(
            makePolicy(GAME, Side.jack, "shortest_path"),
            makePolicy(GAME, Side.police, "random"),
            seed=seed,
            singleNight=True,
        )
        s.advance()
        assert s.over and s.step() is None and s.phase == TurnPhase.over
        assert s.facts.night <= 1  # night 2 never starts to be played
        if s.end is None:  # Jack got home
            assert s.outcome == Outcome.JACK_ESCAPED_NIGHT and s.winner == Side.jack
        else:
            assert s.outcome in (Outcome.JACK_ARRESTED, Outcome.JACK_OUT_OF_MOVES) and s.winner == Side.police


def test_greedy_trained_policies_take_their_likeliest_move(tmp_path):
    checkpoint = policeCheckpoint(tmp_path)
    sampling = makePolicy(GAME, Side.police, checkpoint)
    assert isinstance(sampling, TrainedPolicy) and not sampling.greedy
    s = Session.watch(
        makePolicy(GAME, Side.jack, "evasive"), makePolicy(GAME, Side.police, checkpoint, greedy=True), seed=3
    )
    police = s.policies[Side.police]
    assert isinstance(police, TrainedPolicy) and police.greedy
    s.step()  # Jack's move
    for _ in range(5):  # the officers move
        assert s.sideToMove == Side.police
        best = s.view.legalCommands()[int(police.probabilities(s.view).argmax())]
        assert s.step() == best


def test_a_watched_game_traces_jacks_decisions_and_the_result(caplog):
    caplog.set_level(logging.INFO, logger="whitechapel.play")
    s = Session.watch(
        makePolicy(GAME, Side.jack, "shortest_path"), makePolicy(GAME, Side.police, "random"), seed=3, singleNight=True
    )
    s.advance()
    lines = [r.getMessage() for r in caplog.records if r.name == "whitechapel.play.session"]
    assert lines[:2] == ["jack: shortest_path", "police: random"]  # the names they are registered under
    assert lines[2].startswith("seed 3: hideout spot ") and ", crime scene spot " in lines[2]
    assert lines[3].startswith("night 1, ") and " moves left: Jack " in lines[3]
    assert lines[-1] == f"result: {outcomeLabel(present(s.outcome))}"
    assert not any("Officer" in line for line in lines)  # the police's decisions only at DEBUG

    caplog.clear()
    Session.watch(makePolicy(GAME, Side.jack, "shortest_path"), makePolicy(GAME, Side.police, "random"))
    drawn = [r.getMessage() for r in caplog.records if r.getMessage().startswith("seed ")]
    assert len(drawn) == 1  # no seed given: one is drawn and logged, to watch the game again


# ---------- assist the police ----------


def test_assisting_the_police_starts_with_the_setup():
    s = Session.assistPolice(makePolicy(GAME, Side.police, "heuristic"))
    assert s.inSetup and s.sideToMove is None and s.options() == []
    assert s.play(ReportJackMove(MoveKind.normal)) == ["nobody moves now: enter the night's setup"]
    rules = present(s.setupRules())
    assert not rules.needsHideout() and rules.murderCount() == 1
    bad = legalSetup(s)
    bad.police = bad.police[:4]
    assert s.setup(bad) and s.inSetup
    assert s.setup(legalSetup(s)) == [] and not s.inSetup


def test_a_mirrored_jacks_moves_are_entered_as_reports():
    s = Session.assistPolice(makePolicy(GAME, Side.police, "heuristic"))
    s.setup(legalSetup(s))
    assert s.sideToMove == Side.jack and s.seatToMove == Seat.mirrored and s.suggest() == []
    assert {type(c).__name__ for c in s.options()} == {"ReportJackMove", "ReportJackEscape", "ReportJackStuck"}
    assert s.play(ReportJackMove(MoveKind.normal)) == []
    assert s.sideToMove == Side.police and s.seatToMove == Seat.human


def test_searches_against_a_mirrored_jack_need_their_result():
    s = Session.assistPolice(makePolicy(GAME, Side.police, "heuristic"))
    s.setup(legalSetup(s))
    s.play(ReportJackMove(MoveKind.normal))
    for _ in steps():
        if any(isinstance(c, PoliceSearch) for c in s.options()):
            break
        s.play(stayPut(s))
    search = first(s, PoliceSearch)
    assert s.play(search) == ["say whether the search found a clue"]
    search.clue = True
    assert s.play(search) == []
    assert [c.id for c in s.game.trackingFacade.publicRecord.cluesTonight] == [search.at.id]


def test_illegal_moves_are_refused_with_a_reason():
    s = Session.assistPolice(makePolicy(GAME, Side.police, "heuristic"))
    s.setup(legalSetup(s))
    s.play(ReportJackMove(MoveKind.normal))
    move = first(s, MovePolice)
    far = next(c for c in s.game.graphFacade.crossings() if all(c != o.to for o in moves(s)))
    assert s.play(MovePolice(move.police, far))[0].startswith("not a legal move now")


def test_a_bot_suggests_one_move_and_a_network_its_top_moves(tmp_path):
    bot = Session.assistPolice(makePolicy(GAME, Side.police, "heuristic"))
    bot.setup(legalSetup(bot))
    bot.play(ReportJackMove(MoveKind.normal))
    (tip,) = bot.suggest()
    assert tip.probability is None and tip.command in bot.options()

    net = Session.assistPolice(makePolicy(GAME, Side.police, policeCheckpoint(tmp_path)))
    net.setup(legalSetup(net))
    net.play(ReportJackMove(MoveKind.normal))
    tips = net.suggest(k=3)
    assert len(tips) == 3 and all(t.command in net.options() for t in tips)
    probabilities = [t.probability for t in tips if t.probability is not None]
    assert len(probabilities) == 3 and probabilities == sorted(probabilities, reverse=True)
    assert 0 < sum(probabilities) <= 1 + 1e-9 and tips[0].label.startswith("Officer 1")


def test_an_assisted_police_game_runs_to_jacks_escape():
    s = Session.assistPolice(makePolicy(GAME, Side.police, "heuristic"))
    for night in range(4):
        assert s.setup(legalSetup(s)) == []
        if night == 2:  # the double event: the police act first
            playPoliceTurn(s)
        s.play(ReportJackMove(MoveKind.normal))
        playPoliceTurn(s)
        s.play(ReportJackEscape())
    assert s.over and s.end is GameEnd.jackEscaped


def test_a_reported_arrest_wins_for_the_police():
    s = Session.assistPolice()
    s.setup(legalSetup(s))
    s.play(ReportJackMove(MoveKind.normal))
    for _ in steps():
        if any(isinstance(c, PoliceArrest) for c in s.options()):
            break
        s.play(stayPut(s))
    arrest = first(s, PoliceArrest)
    arrest.arrested = True
    assert s.play(arrest) == [] and s.end is GameEnd.jackArrested


# ---------- assist Jack ----------


def test_assisting_jack_enters_his_hideout_with_the_first_setup():
    s = Session.assistJack(makePolicy(GAME, Side.jack, "evasive"))
    rules = present(s.setupRules())
    assert rules.needsHideout()
    setup = legalSetup(s)
    assert s.setup(setup) == []
    assert s.game.trackingFacade.hideout() == setup.hideout and s.jackKnown


def test_jack_gets_real_moves_and_suggestions_the_mirrored_police_are_entered():
    s = Session.assistJack(makePolicy(GAME, Side.jack, "evasive"))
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
    trackingFacade = s.game.trackingFacade
    s.play(first(s, MoveJackNormal))
    for _ in steps():
        if any(isinstance(c, PoliceSearch) for c in s.options()):
            break
        s.play(stayPut(s))
    search = first(s, PoliceSearch)
    onTrail = trackingFacade.isClue(search.at)
    assert search.clue is None and s.play(search) == []  # no result needed: the engine knows
    assert s.answer(search) == onTrail  # what the tool tells the officer at the board
    assert (search.at in trackingFacade.publicRecord.cluesTonight) == onTrail
    assert (search.at in trackingFacade.publicRecord.emptyTonight) == (not onTrail)


def test_labels_read_like_the_game():
    s = Session.assistPolice()
    s.setup(legalSetup(s))
    assert describe(ReportJackMove(MoveKind.coach)) == "Jack took a coach"
    s.play(ReportJackMove(MoveKind.normal))
    move = first(s, MovePolice)
    assert describe(move) == "Officer 1 moves"  # crossings have no number: they're shown on the board
    search = PoliceSearch(move.police, s.game.graphFacade.spots()[0], clue=True)
    assert describe(search) == f"Officer 1 searches spot {search.at.label}: clue"
    assert "n" not in describe(search).split()[-2]  # never an internal id


# ---------- what a client reads ----------


def test_the_phase_follows_the_game():
    s = Session.assistPolice()
    assert s.phase == TurnPhase.setup
    s.setup(legalSetup(s))
    assert s.phase == TurnPhase.jackMoves
    s.play(ReportJackMove(MoveKind.normal))
    assert s.phase == TurnPhase.policeMove
    playPoliceTurn(s)
    assert s.phase == TurnPhase.jackMoves
    s.play(ReportJackMove(MoveKind.normal))
    for _ in steps():
        if s.phase != TurnPhase.policeMove:
            break
        s.play(stayPut(s))
    assert s.phase == TurnPhase.policeClues
    for _ in steps():  # an officer with two spots to search: the first is empty
        searches = [c for c in s.options() if isinstance(c, PoliceSearch)]
        if len(searches) > 1:
            break
        searches[0].clue = False
        s.play(searches[0])
    searches[0].clue = False
    s.play(searches[0])
    assert s.phase == TurnPhase.policeSearching  # searching on: no arrest now
    assert not any(isinstance(c, PoliceArrest) for c in s.options())
    playPoliceTurn(s)
    s.play(ReportJackStuck())
    assert s.over and s.phase == TurnPhase.over and s.sideToMove is None


def test_jacks_phases_coach_and_declaring():
    s = Session.assistJack()
    s.setup(legalSetup(s))
    s.play(first(s, MoveJackCoach))
    assert s.phase == TurnPhase.jackCoach  # the coach's second leg is still to come

    move = None
    for murder in present(Session.assistJack().setupRules()).murderSpots():  # Jack starts next to his hideout
        s = Session.assistJack()
        setup = legalSetup(s)
        home = next(
            (h for h in present(s.setupRules()).hideouts() if loadBoard().spotDistances[murder.idx][h.idx] == 1),
            None,
        )
        if home is None:
            continue
        setup.murders, setup.hideout = (murder,), home
        assert s.setup(setup) == []
        move = next((c for c in s.options() if isinstance(c, MoveJackNormal) and c.to == home), None)
        if move is not None:
            break
    assert move is not None, "no murder spot next to a hideout"
    assert s.play(move) == [] and s.phase == TurnPhase.jackDeclares
    assert {describe(c) for c in s.options()} == {"Jack declares his escape", "Jack stays silent"}


def test_the_facts_on_the_table():
    s = Session.assistJack()
    setup = legalSetup(s)
    s.setup(setup)
    f = s.facts
    assert f.night == 0 and f.actor == ActorType.jack and f.hideout == setup.hideout
    assert f.jackSpot == setup.murders[0] and f.publicRecord.crimeScenesTonight == [setup.murders[0]]
    assert list(f.policePositions.values()) == list(setup.police)
    assert (f.movesLeft, f.coachLeft, f.alleyLeft) == (17, 3, 2) and f.moveTrack > 0  # Time of the Crime III
    s.play(first(s, MoveJackNormal))
    assert f.movesLeft == 16 and f.actor == ActorType.police_1

    police = Session.assistPolice()
    police.setup(legalSetup(police))
    police.play(ReportJackMove(MoveKind.normal))
    assert police.facts.jackSpot is None and police.facts.hideout is None  # Jack is at the board
    with pytest.raises(ValueError, match="the board tells"):
        police.answer(PoliceSearch(Actor(actorType=ActorType.police_1), setup.murders[0]))


def test_suggestions_are_asked_once_per_decision():
    s = Session.assistPolice(makePolicy(GAME, Side.police, "random"))
    s.setup(legalSetup(s))
    assert s.suggestions() == []  # a mirrored Jack to enter: nothing to suggest
    s.play(ReportJackMove(MoveKind.normal))
    tips = s.suggestions()
    assert len(tips) == 1 and s.suggestions() is tips  # a random bot's pick stays put
    s.play(tips[0].command)
    assert s.suggestions() is not tips
    assert (
        Session.watch(
            makePolicy(GAME, Side.jack, "evasive"), makePolicy(GAME, Side.police, "heuristic"), seed=1
        ).suggestions()
        == []
    )  # policies play by themselves


def test_the_session_keeps_the_running_log():
    s = Session.assistPolice()
    s.setup(legalSetup(s))
    s.play(ReportJackMove(MoveKind.coach))
    assert [line.text for line in s.log.lines][-3:] == [
        f"Crime scene at spot {s.facts.publicRecord.crimeScenesTonight[0].label}",
        "Jack takes a coach",
        "Jack takes a coach",
    ]


# ---------- undo and redo ----------


def position(s: Session) -> dict:
    """Everything a session shows and a policy reads at this point of the game:
    the board, the public record and the belief (through both sides'
    observations), the belief itself, the log and the legal moves."""
    facts = s.facts
    seen = {
        "phase": s.phase,
        "end": s.end,
        "night": facts.night,
        "moveTrack": facts.moveTrack,
        "actor": facts.actor,
        "jack": facts.jackSpot.id if facts.jackSpot else None,
        "hideout": facts.hideout.id if facts.hideout else None,
        "police": {officer: loc.id for officer, loc in facts.policePositions.items()},
        "log": [line.text for line in s.log.lines],
        "options": [describe(c) for c in s.options()],
    }
    if s.sideToMove is not None:  # a night under way: the belief and what each side observes
        seen["belief"] = (
            np.round(facts.belief.locationBelief(), 9).tolist(),
            np.round(facts.belief.hideoutBelief(), 9).tolist(),
        )
        h = hashlib.sha256()
        for side in Side:
            if side == Side.police or s.jackKnown:
                digest(s.view.observe(side), h)
        seen["observations"] = h.hexdigest()
    return seen


@pytest.mark.parametrize("drawsBetweenMoves", [False, True])
def test_undo_takes_moves_back_across_a_night_and_redo_plays_them_again(drawsBetweenMoves):
    s = Session.watch(
        makePolicy(GAME, Side.jack, "evasive"), makePolicy(GAME, Side.police, "heuristic"), seed=1
    )  # Jack gets home with his first move
    positions = [position(s)]

    def step():
        s.step()
        positions.append(position(s))
        if drawsBetweenMoves:  # whatever else draws from random doesn't change the next night's random setup
            random.random()

    for _ in steps():
        if s.facts.night == 1:
            break
        step()
    for _ in range(4):
        step()
    last = len(positions) - 1
    for back in range(1, 7):
        assert s.undo() is not None
        assert position(s) == positions[last - back]
    assert positions[last - 6]["night"] == 0  # the next night's random setup was taken back too
    for forward in range(5, -1, -1):
        assert s.redo() is not None
        assert position(s) == positions[last - forward]
    assert s.redo() is None and not s.canRedo


def test_a_finished_game_is_stepped_back_into_and_ends_the_same_again():
    s = Session.watch(makePolicy(GAME, Side.jack, "evasive"), makePolicy(GAME, Side.police, "heuristic"), seed=3)
    s.advance()
    end, outcome = position(s), s.outcome
    assert s.undo() is not None and not s.over and s.canRedo
    assert s.redo() is not None and s.over and s.outcome == outcome and position(s) == end


def mirroredUpToASearch(seed: int) -> Session:
    s = Session.assistPolice(makePolicy(GAME, Side.police, "heuristic"), seed=seed)
    s.setup(legalSetup(s))
    s.play(ReportJackMove(MoveKind.normal))
    for _ in steps():
        if any(isinstance(c, PoliceSearch) for c in s.options()):
            break
        s.play(stayPut(s))
    return s


def test_a_mis_entered_result_is_corrected_as_if_it_was_never_played():
    wrong = mirroredUpToASearch(7)
    search = first(wrong, PoliceSearch)
    search.clue = True
    wrong.play(search)
    clued = position(wrong)
    search.clue = False  # changing the command afterwards doesn't change what was played
    wrong.undo()
    assert describe(present(wrong.redo())).endswith(": clue") and position(wrong) == clued
    assert describe(present(wrong.undo())).endswith(": clue")
    assert wrong.play(search) == [] and not wrong.canRedo  # the right result, and the wrong one is forgotten

    right = mirroredUpToASearch(7)
    direct = first(right, PoliceSearch)
    direct.clue = False
    right.play(direct)
    assert position(wrong) == position(right)  # the board, the public record and the belief alike
    assert position(wrong) != clued


def test_undo_reaches_back_through_a_setup_without_a_seed():
    s = Session.assistPolice()  # a seed is drawn: the belief replays the same
    s.setup(legalSetup(s))
    s.play(ReportJackMove(MoveKind.coach))
    after = position(s)
    assert describe(present(s.undo())) == "Jack took a coach"
    assert isinstance(s.undo(), NightSetup) and s.inSetup and s.played == 0
    assert s.undo() is None
    s.redo()
    s.redo()
    assert position(s) == after and s.redo() is None


def test_suggestions_follow_an_undo(tmp_path):
    checkpoint = policeCheckpoint(tmp_path)

    def upToOfficerTwo(firstMove: int) -> Session:
        s = Session.assistPolice(makePolicy(GAME, Side.police, checkpoint), seed=4)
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


def test_a_session_without_a_seed_replays_from_the_seed_it_reports():
    # its policies draw from that seed too, so a game watched without one can be played again
    def watched(seed: int | None) -> tuple[Session, list[Command]]:
        jack, police = makePolicy(GAME, Side.jack, "evasive"), makePolicy(GAME, Side.police, "heuristic")
        session = Session(Seat.policy, Seat.policy, jack, police, seed)
        return session, session.advance(limit=60)

    first, moves = watched(None)
    assert watched(first.seed)[1] == moves
