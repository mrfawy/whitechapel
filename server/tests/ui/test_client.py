"""The pygame client (doc/rl-review.md R12), driven like a person would: clicks on
highlighted board locations and on panel buttons, under a headless display."""

import pygame

from commands.police_commands import PoliceArrest, PoliceSearch
from fsm.game_status import GameStatus
from play import Seat, Session
from play.labels import outcomeLabel
from rl.side import Side
from tests.bounded import steps
from ui.client.client import Client
from ui.client.setup_draft import SetupDraft
from ui.geometry import xy


def client(makeSession) -> Client:
    c = Client(makeSession, "test")
    c.update()
    c.draw()
    return c


def press(c: Client, label: str):
    c.draw()
    button = next(b for b in c.shown if b.label == label)
    c.onClick(button.rect.center)
    c.update()


def buttonWith(c: Client, text: str) -> str:
    """The label of the shown button containing `text`."""
    c.draw()
    return next(b.label for b in c.shown if text in b.label)


def click(c: Client, loc):
    c.onClick(xy(loc))
    c.update()


def enterSetup(c: Client, time: str = "III"):
    d = c.draft
    for _ in steps():
        if d.step not in ("officers", "murders", "hideout"):
            break
        click(c, d.candidates()[0])
    press(c, time)
    press(c, "Confirm setup")


# ---------- the setup draft ----------


def test_the_setup_draft_goes_officers_murder_time_then_confirm():
    s = Session.assistPolice()
    d = SetupDraft(s.setupRules())
    assert d.step == "officers" and d.prompt() == "Click officer 1's crossing"
    for _ in range(5):
        assert d.pick(d.candidates()[0])
    assert d.step == "murders" and not d.pick(s.game.graphFacade.getAllCrossings()[0])  # not a murder spot
    d.pick(d.candidates()[0])
    assert d.step == "time"  # a mirrored Jack: no hideout
    d.setTime(2)
    assert d.step == "confirm" and s.setup(d.toSetup()) == []


def test_undo_takes_back_the_last_choice():
    d = SetupDraft(Session.assistJack().setupRules())
    for _ in range(5):
        d.pick(d.candidates()[0])
    d.pick(d.candidates()[0])
    assert d.step == "hideout"  # the engine knows Jack: his hideout on night 1
    d.pick(d.candidates()[0])
    d.setTime(4)
    for step in ("time", "hideout", "murders", "officers"):
        assert d.step == "confirm" or d.step != step
        d.undo()
        assert d.step == step


def test_officers_already_placed_are_not_offered_again():
    d = SetupDraft(Session.assistPolice().setupRules())
    first = d.candidates()[0]
    d.pick(first)
    assert first not in d.candidates() and not d.pick(first)


# ---------- assisting the police ----------


def test_the_police_assistant_from_setup_to_a_search_result():
    c = client(lambda: Session.assistPolice("heuristic", seed=3))
    assert c.draft is not None and c.prompt().startswith("Night 1 setup")
    enterSetup(c)
    assert c.draft is None and c.prompt() == "What did Jack do?"
    press(c, "Jack made a normal move")
    assert c.session.sideToMove == Side.police and c.suggestions()
    for _ in steps():
        if any(isinstance(cmd, (PoliceSearch, PoliceArrest)) for cmd in c.session.options()):
            break
        press(c, "Play suggested")
    spot = c.turn.targets()[0]
    click(c, spot)
    if c.turn.choices:
        press(c, buttonWith(c, "searches"))
    assert c.prompt() == f"What did the search at spot {spot.label} find?"  # the printed number
    press(c, "Clue found")
    assert spot in c.session.game.trackingFacade.publicRecord.cluesTonight


def test_cancel_drops_a_pending_choice():
    c = client(lambda: Session.assistPolice(seed=3))
    enterSetup(c)
    press(c, "Jack made a normal move")
    for _ in steps():
        if any(isinstance(cmd, PoliceSearch) for cmd in c.session.options()):
            break
        here = c.session.game.trackingFacade.getPoliceLocation
        click(c, next(cmd.to for cmd in c.session.options() if cmd.to == here(cmd.police)))
    click(c, c.turn.targets()[0])
    if c.turn.choices:
        press(c, buttonWith(c, "searches"))
    press(c, "Cancel")
    assert c.turn.awaitingResult is None and not c.turn.choices


def test_a_reported_escape_moves_on_to_the_next_nights_setup():
    c = client(lambda: Session.assistPolice(seed=3))
    enterSetup(c)
    press(c, "Jack moved and declared his escape")
    assert c.draft is not None and c.session.game.trackingFacade.getNight() == 1


def test_jack_cant_move_ends_the_game_and_offers_a_new_one():
    c = client(lambda: Session.assistPolice(seed=3))
    enterSetup(c)
    press(c, "Jack can't move")
    assert c.session.status == GameStatus.JACK_LOST and "police win" in c.prompt()
    press(c, "New game")
    assert c.draft is not None and not c.session.over


# ---------- assisting Jack ----------


def test_the_jack_assistant_tells_what_to_answer_to_a_search():
    c = client(lambda: Session.assistJack("evasive", seed=4))
    enterSetup(c)
    assert c.session.seatToMove == Seat.human and c.suggestions()
    press(c, "Play suggested")
    tf = c.session.game.trackingFacade
    for _ in steps():
        if any(isinstance(cmd, PoliceSearch) for cmd in c.session.options()):
            break
        here = tf.getPoliceLocation
        click(c, next(cmd.to for cmd in c.session.options() if cmd.to == here(cmd.police)))
    spot = c.turn.targets()[0]
    click(c, spot)
    if c.turn.choices:
        press(c, buttonWith(c, "searches"))
    found = spot in tf.publicRecord.cluesTonight
    assert c.messages and c.messages[0][0] == f"Tell them: {'a CLUE' if found else 'nothing'} at spot {spot.label}"


# ---------- watching ----------


def test_watching_steps_when_paused():
    c = client(lambda: Session.watch("evasive", "heuristic", seed=1))
    press(c, "Pause")
    left = c.session.game.trackingFacade.movesLeft()
    press(c, "Step")
    assert c.session.game.trackingFacade.movesLeft() == left - 1


# ---------- the belief overlay ----------


def test_the_belief_button_cycles_off_location_hideout_and_is_kept_for_a_new_game():
    from ui.belief_layer import BeliefView

    c = client(lambda: Session.assistPolice(seed=3))
    assert c.beliefView == BeliefView.off
    press(c, "Belief: off")
    assert c.beliefView == BeliefView.location
    press(c, "Belief: Jack's location")
    assert c.beliefView == BeliefView.hideout
    c.onKey(pygame.K_b)
    assert c.beliefView == BeliefView.off
    c.onKey(pygame.K_b)
    enterSetup(c)
    press(c, "Jack can't move")
    press(c, "New game")
    assert c.beliefView == BeliefView.location  # kept across games


def test_the_overlay_strength_follows_the_probability():
    from ui.belief_layer import UIBelief

    assert UIBelief.strength(0.30) == UIBelief.strength(0.9) == 1.0  # 30% and up: fully opaque
    assert UIBelief.strength(0.01) < 0.2 < 0.5 < UIBelief.strength(0.10) < 1.0
    uniform = UIBelief.strength(1 / 150)  # a belief spread evenly over the board stays faint
    assert uniform < 0.2


def test_watching_a_single_greedy_night_to_its_end():
    c = Client(lambda: Session.watch("evasive", "heuristic", seed=1, greedy=True, singleNight=True), "test", delay=0)
    for _ in steps(1000):
        if c.session.over:
            break
        c.update()  # one move each time: no delay
        c.draw()
    assert c.session.facts.night <= 1 and c.prompt() == outcomeLabel(c.session.outcome)
    press(c, "New game")
    assert not c.session.over and c.session.facts.night == 0
