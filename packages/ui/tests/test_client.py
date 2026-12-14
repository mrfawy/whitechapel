"""The pygame client (doc/rl-review.md R12), driven like a person would: clicks on
highlighted board locations and on panel buttons, under a headless display."""

import re
import warnings

import pygame
import pytest

from whitechapel.agents import makePolicy
from whitechapel.core.testing.bounded import steps
from whitechapel.core.testing.present import present
from whitechapel.env.commands.police_commands import MovePolice, PoliceArrest, PoliceSearch
from whitechapel.env.components.graph.board_loader import loadBoard
from whitechapel.env.components.graph.jack_location import JackLocation
from whitechapel.env.rl.outcome import Outcome
from whitechapel.env.rl.side import Side
from whitechapel.env.rl.whitechapel_game import WhitechapelGame
from whitechapel.play import Seat, Seating, Session, TurnPhase
from whitechapel.play.labels import describe, officerName, outcomeLabel
from whitechapel.ui import palette
from whitechapel.ui.client.client import Client
from whitechapel.ui.client.icon_button import IconButton
from whitechapel.ui.client.key_bindings import KeyBindings
from whitechapel.ui.client.setup_draft import SetupDraft
from whitechapel.ui.client.setup_step import SetupStep
from whitechapel.ui.geometry import xy

GAME = WhitechapelGame()


def client(makeSession) -> Client:
    c = Client(makeSession, "test", KeyBindings.load(), delay=0.6)
    c.controller.tick()
    c.draw()
    return c


def press(c: Client, label: str):
    c.draw()
    button = next(b for b in c.shown if b.label == label)
    c.onLeftClick(present(button.rect).center)  # a shown button has been drawn
    c.controller.tick()


def buttonWith(c: Client, text: str) -> str:
    """The label of the shown button containing `text`."""
    c.draw()
    return next(b.label for b in c.shown if text in b.label)


def click(c: Client, loc):
    c.onLeftClick(xy(loc))
    c.controller.tick()


def stayingPut(c: Client):
    """The crossing the officer to move stands on (he stays put)."""
    positions = c.controller.session.facts.policePositions
    moves = [command for command in c.controller.session.options() if isinstance(command, MovePolice)]
    return next(command.to for command in moves if command.to == positions[command.police.actorType])


def enterSetup(c: Client, time: str = "III"):
    d = present(c.controller.draft)  # the client drafts the setup it waits for
    for _ in steps():
        if d.step not in (SetupStep.officers, SetupStep.murders, SetupStep.hideout):
            break
        click(c, d.candidates()[0])
    press(c, time)
    press(c, "Confirm setup")


# ---------- the setup draft ----------


def test_the_setup_draft_goes_officers_murder_time_then_confirm():
    s = Session(Seating.assistPolice())
    d = SetupDraft(present(s.setupRules()))
    assert d.step == SetupStep.officers and d.prompt() == "Click officer 1's crossing"
    for _ in range(5):
        assert d.pick(d.candidates()[0])
    assert d.step == SetupStep.murders and not d.pick(d.rules.policeCrossings()[0])  # not a murder spot
    d.pick(d.candidates()[0])
    assert d.step == SetupStep.time  # a mirrored Jack: no hideout
    d.setTime(2)
    assert d.step == SetupStep.confirm and s.setup(d.toSetup()) == []


def test_undo_takes_back_the_last_choice():
    d = SetupDraft(present(Session(Seating.assistJack()).setupRules()))
    for _ in range(5):
        d.pick(d.candidates()[0])
    d.pick(d.candidates()[0])
    assert d.step == SetupStep.hideout  # the engine knows Jack: his hideout on night 1
    d.pick(d.candidates()[0])
    d.setTime(4)
    for step in (SetupStep.time, SetupStep.hideout, SetupStep.murders, SetupStep.officers):
        assert d.step == SetupStep.confirm or d.step != step
        d.undo()
        assert d.step == step


def test_officers_already_placed_are_not_offered_again():
    d = SetupDraft(present(Session(Seating.assistPolice()).setupRules()))
    first = d.candidates()[0]
    d.pick(first)
    assert first not in d.candidates() and not d.pick(first)


# ---------- assisting the police ----------


def test_the_police_assistant_from_setup_to_a_search_result():
    c = client(lambda: Session(Seating.assistPolice(makePolicy(GAME, Side.police, "heuristic")), seed=3))
    assert c.controller.draft is not None and c.prompts.prompt().startswith("Night 1 setup")
    enterSetup(c)
    assert c.controller.draft is None and c.prompts.prompt() == "What did Jack do?"
    press(c, "Jack made a normal move")
    assert c.controller.session.sideToMove == Side.police and c.controller.session.suggestions()
    for _ in steps():
        if any(isinstance(command, (PoliceSearch, PoliceArrest)) for command in c.controller.session.options()):
            break
        press(c, "Play suggested")
    spot = c.controller.turn.targets()[0]
    assert isinstance(spot, JackLocation)
    click(c, spot)
    if c.controller.turn.choices:
        press(c, buttonWith(c, "searches"))
    assert c.prompts.prompt() == f"Officer 1: what's at spot {spot.label}?"  # the printed number
    press(c, "Clue found")
    assert spot in c.controller.session.facts.publicRecord.cluesTonight


def suggestingACheck(c: Client):
    """Play the police's suggestions (Jack moving normally) until one is a search or arrest."""
    for _ in steps():
        if c.controller.suggestedCheck() is not None:
            return
        if c.controller.session.sideToMove == Side.jack:
            press(c, "Jack made a normal move")
        else:
            press(c, "Play suggested")
    raise AssertionError("the police never suggested a search or arrest")


def test_one_key_plays_the_suggested_search_with_what_the_board_found():
    c = client(lambda: Session(Seating.assistPolice(makePolicy(GAME, Side.police, "heuristic")), seed=3))
    enterSetup(c)
    suggestingACheck(c)
    check = present(c.controller.suggestedCheck())
    officer, at = officerName(check.police.actorType), check.at.label
    assert c.prompts.prompt() in (f"{officer}: what's at spot {at}?", f"{officer}: is Jack at spot {at}?")
    asked, played = describe(check), c.controller.session.played  # before playing it fills in the result
    c.onKey(c.keys.nothing)
    assert c.controller.session.played == played + 1 and c.controller.turn.awaitingResult is None
    empty = ": nothing" if isinstance(check, PoliceSearch) else ": nobody"
    assert describe(present(c.controller.session.undo())) == asked + empty
    c.controller.tick()
    c.onKey(c.keys.found)
    assert c.controller.session.played == played + 1
    if isinstance(check, PoliceSearch):
        assert check.at in c.controller.session.facts.publicRecord.cluesTonight
    else:
        assert c.controller.session.over


def test_the_found_and_nothing_keys_answer_a_search_entered_by_hand():
    c = client(lambda: Session(Seating.assistPolice(makePolicy(GAME, Side.police, "heuristic")), seed=3))
    enterSetup(c)
    suggestingACheck(c)
    check = present(c.controller.suggestedCheck())
    click(c, check.at)
    if c.controller.turn.choices:
        c.controller.choose(next(command for command in c.controller.turn.choices if type(command) is type(check)))
    assert c.controller.turn.awaitingResult is not None and c.controller.suggestedCheck() is None
    played = c.controller.session.played
    c.onKey(c.keys.nothing)
    assert c.controller.session.played == played + 1


def test_a_clue_no_route_of_jack_fits_is_played_with_an_alert_that_undo_clears():
    c = client(lambda: Session(Seating.assistPolice(makePolicy(GAME, Side.police, "heuristic")), seed=3))
    enterSetup(c)
    press(c, "Jack made a normal move")  # tonight Jack has been on the crime scene and a spot next to it
    crime = c.controller.session.facts.publicRecord.crimeScenesTonight[0]
    far = None
    for _ in steps():
        far = next(
            (
                command
                for command in c.controller.session.options()
                if isinstance(command, PoliceSearch) and loadBoard().spotDistances[crime.idx, command.at.idx] >= 2
            ),
            None,
        )
        if far is not None or c.controller.session.sideToMove == Side.jack:
            break
        press(c, "Play suggested")
    search = present(far)
    c.controller.choose(search)
    c.controller.result(found=True)  # a clue where Jack can't have been yet: played, with an alert
    assert search.at in c.controller.session.facts.publicRecord.cluesTonight
    assert (
        c.controller.messages[0].text == "Doesn't fit any route of Jack:"
        and c.controller.messages[0].color == palette.ERROR
    )
    press(c, "Undo")
    assert (
        c.controller.messages[0].text.startswith("Took back")
        and search.at not in c.controller.session.facts.publicRecord.cluesTonight
    )
    c.controller.choose(search)
    c.controller.result(found=False)  # nothing there fits
    assert not c.controller.messages


def test_cancel_drops_a_pending_choice():
    c = client(lambda: Session(Seating.assistPolice(), seed=3))
    enterSetup(c)
    press(c, "Jack made a normal move")
    for _ in steps():
        if any(isinstance(command, PoliceSearch) for command in c.controller.session.options()):
            break
        click(c, stayingPut(c))
    click(c, c.controller.turn.targets()[0])
    if c.controller.turn.choices:
        press(c, buttonWith(c, "searches"))
    press(c, "Cancel")
    assert c.controller.turn.awaitingResult is None and not c.controller.turn.choices


def test_a_reported_escape_moves_on_to_the_next_nights_setup():
    c = client(lambda: Session(Seating.assistPolice(), seed=3))
    enterSetup(c)
    press(c, "Jack moved and declared his escape")
    assert c.controller.draft is not None and c.controller.session.facts.night == 1


def test_jack_cant_move_ends_the_game_and_offers_a_new_one():
    c = client(lambda: Session(Seating.assistPolice(), seed=3))
    enterSetup(c)
    press(c, "Jack can't move")
    assert c.controller.session.outcome == Outcome.JACK_OUT_OF_MOVES and "police win" in c.prompts.prompt()
    press(c, "New game")
    assert c.controller.draft is not None and not c.controller.session.over


# ---------- assisting Jack ----------


def test_the_jack_assistant_tells_what_to_answer_to_a_search():
    c = client(lambda: Session(Seating.assistJack(makePolicy(GAME, Side.jack, "evasive")), seed=4))
    enterSetup(c)
    assert c.controller.session.seatToMove == Seat.human and c.controller.session.suggestions()
    press(c, "Play suggested")
    facts = c.controller.session.facts
    for _ in steps():
        if any(isinstance(command, PoliceSearch) for command in c.controller.session.options()):
            break
        click(c, stayingPut(c))
    spot = c.controller.turn.targets()[0]
    assert isinstance(spot, JackLocation)
    click(c, spot)  # a left click searches
    found = spot in facts.publicRecord.cluesTonight
    assert c.controller.tell == f"Tell them: {'a CLUE' if found else 'nothing'} at spot {spot.label}"
    c.draw()  # in the banner
    press(c, "Undo")
    assert c.controller.tell is None


# ---------- watching ----------


def test_watching_steps_when_paused():
    c = client(
        lambda: Session(
            Seating.watch(makePolicy(GAME, Side.jack, "evasive"), makePolicy(GAME, Side.police, "heuristic")), seed=1
        )
    )
    press(c, "Pause")
    played = c.controller.session.played
    press(c, "Step")
    assert c.controller.session.played == played + 1


# ---------- undo and redo ----------


def test_undo_takes_back_a_mirrored_move_and_redo_plays_it_again():
    c = client(lambda: Session(Seating.assistPolice(makePolicy(GAME, Side.police, "heuristic")), seed=3))
    assert not next(b for b in c.shown if b.label == "Undo").enabled  # nothing played yet
    enterSetup(c)
    press(c, "Jack made a normal move")
    assert c.controller.session.sideToMove == Side.police
    press(c, "Undo")
    assert (
        c.controller.session.sideToMove == Side.jack
        and c.controller.messages[0].text == "Took back: Jack made a normal move"
    )
    press(c, "Redo")
    assert (
        c.controller.session.sideToMove == Side.police
        and c.controller.messages[0].text == "Played again: Jack made a normal move"
    )
    press(c, "Undo")
    press(c, "Undo")  # the night's setup too: it's drafted again
    assert (
        c.controller.session.phase == TurnPhase.setup
        and c.controller.draft is not None
        and not c.controller.draft.history
    )


def test_the_one_undo_takes_back_setup_choices_then_the_move_before():
    c = client(lambda: Session(Seating.assistPolice(makePolicy(GAME, Side.police, "heuristic")), seed=3))
    enterSetup(c)
    press(c, "Jack made a normal move")
    press(c, "Undo")
    press(c, "Undo")  # the setup, drafted again
    d = present(c.controller.draft)
    click(c, d.candidates()[0])
    click(c, d.candidates()[0])
    press(c, "Undo")
    assert len(d.officers) == 1 and c.controller.session.phase == TurnPhase.setup  # a choice of the draft, not a move
    c.draw()
    assert not next(b for b in c.shown if b.label == "Redo").enabled  # replaying the setup would drop the click
    press(c, "Undo")
    assert not d.officers and c.controller.session.phase == TurnPhase.setup


def test_redo_on_a_setup_not_yet_begun_plays_the_setup_taken_back():
    c = client(lambda: Session(Seating.assistPolice(makePolicy(GAME, Side.police, "heuristic")), seed=3))
    enterSetup(c)
    press(c, "Jack made a normal move")
    press(c, "Undo")
    press(c, "Undo")
    assert c.controller.session.phase == TurnPhase.setup and not present(c.controller.draft).history
    press(c, "Redo")
    assert c.controller.draft is None and c.controller.session.phase != TurnPhase.setup
    press(c, "Redo")
    assert c.controller.session.sideToMove == Side.police


def test_undo_and_redo_are_drawn_as_icons_and_setup_has_no_undo_of_its_own():
    c = client(lambda: Session(Seating.assistPolice(), seed=3))
    labels = [b.label for b in c.shown]
    assert labels.count("Undo") == 1 and not any("choice" in label for label in labels)
    assert all(isinstance(b, IconButton) for b in c.shown if b.label in ("Undo", "Redo"))


def test_a_pending_search_is_dropped_by_an_undo():
    c = client(lambda: Session(Seating.assistPolice(makePolicy(GAME, Side.police, "heuristic")), seed=3))
    enterSetup(c)
    press(c, "Jack made a normal move")
    for _ in steps():
        if any(isinstance(command, PoliceSearch) for command in c.controller.session.options()):
            break
        click(c, stayingPut(c))
    click(c, c.controller.turn.targets()[0])
    if c.controller.turn.choices:
        press(c, buttonWith(c, "searches"))
    assert c.controller.turn.awaitingResult is not None
    c.onKey(c.keys.undo)
    assert c.controller.turn.awaitingResult is None and not c.controller.turn.choices


def test_a_watched_game_pauses_on_undo_and_steps_through_the_moves_taken_back():
    c = client(
        lambda: Session(
            Seating.watch(makePolicy(GAME, Side.jack, "evasive"), makePolicy(GAME, Side.police, "heuristic")), seed=1
        )
    )
    press(c, "Pause")
    for _ in range(5):
        press(c, "Step")
    lines = [line.text for line in c.controller.session.log.lines]
    press(c, "Resume")
    c.onKey(c.keys.undo)
    c.onKey(c.keys.undo)
    assert c.controller.paused and c.controller.session.played == 3
    press(c, "Step")  # the moves taken back come first
    press(c, "Step")
    assert c.controller.session.played == 5 and not c.controller.session.canRedo
    assert [line.text for line in c.controller.session.log.lines] == lines


def test_a_finished_game_can_be_stepped_back_into():
    c = client(lambda: Session(Seating.assistPolice(), seed=3))
    enterSetup(c)
    press(c, "Jack can't move")
    assert c.controller.session.over
    press(c, "Undo")
    assert not c.controller.session.over and c.controller.session.sideToMove == Side.jack


# ---------- keys: the buttons' ----------


def test_space_steps_a_watched_game_only_while_paused():
    c = client(
        lambda: Session(
            Seating.watch(makePolicy(GAME, Side.jack, "evasive"), makePolicy(GAME, Side.police, "heuristic")), seed=1
        )
    )  # the next move is due in 0.6 s
    played = c.controller.session.played
    c.onKey(c.keys.next)  # running: Step is disabled, and so is its key
    assert c.controller.session.played == played
    c.onKey(c.keys.pause)
    assert c.controller.paused and next(b for b in c.actionButtons.buttons() if b.label == "Step").enabled
    c.onKey(c.keys.next)
    assert c.controller.session.played == played + 1
    c.onKey(c.keys.pause)
    assert not c.controller.paused


def test_a_key_acts_only_while_its_button_is_enabled():
    c = client(lambda: Session(Seating.assistPolice(makePolicy(GAME, Side.police, "heuristic")), seed=3))
    c.onKey(c.keys.undo)  # nothing to undo yet
    assert (
        c.controller.draft is not None
        and not c.controller.draft.history
        and c.controller.session.phase == TurnPhase.setup
    )
    click(c, c.controller.draft.candidates()[0])
    c.onKey(c.keys.undo)
    assert not c.controller.draft.officers
    enterSetup(c)
    press(c, "Jack made a normal move")
    for _ in steps():
        if any(isinstance(command, PoliceSearch) for command in c.controller.session.options()):
            break
        click(c, stayingPut(c))
    click(c, c.controller.turn.targets()[0])
    if c.controller.turn.choices:
        press(c, buttonWith(c, "searches"))
    pending, played = c.controller.turn.awaitingResult, c.controller.session.played
    c.onKey(c.keys.next)  # waiting for the search's result: no Play suggested button, so no key
    assert c.controller.turn.awaitingResult is pending and c.controller.session.played == played
    c.onKey(c.keys.cancel)  # Cancel
    assert c.controller.turn.awaitingResult is None
    assert c.controller.suggestedCheck() is not None  # the suggestion is a search again: no Play suggested, so no space
    c.onKey(c.keys.next)
    assert c.controller.session.played == played
    c.onKey(c.keys.nothing)  # the suggested search, played with nothing found
    assert c.controller.session.played == played + 1


# ---------- the belief overlay ----------


def test_the_belief_button_cycles_off_location_hideout_and_is_kept_for_a_new_game():
    from whitechapel.ui.belief_view import BeliefView

    c = client(lambda: Session(Seating.assistPolice(), seed=3))
    assert c.controller.beliefView == BeliefView.off
    press(c, "Belief: off")
    assert c.controller.beliefView == BeliefView.location
    press(c, "Belief: Jack's location")
    assert c.controller.beliefView == BeliefView.hideout
    c.onKey(c.keys.belief)
    assert c.controller.beliefView == BeliefView.off
    c.onKey(c.keys.belief)
    enterSetup(c)
    press(c, "Jack can't move")
    press(c, "New game")
    assert c.controller.beliefView == BeliefView.location  # kept across games


def test_the_overlay_strength_follows_the_probability():
    from whitechapel.ui.belief_layer import BeliefLayer

    assert BeliefLayer.strength(0.30) == BeliefLayer.strength(0.9) == 1.0  # 30% and up: fully opaque
    assert BeliefLayer.strength(0.01) < 0.2 < 0.5 < BeliefLayer.strength(0.10) < 1.0
    uniform = BeliefLayer.strength(1 / 150)  # a belief spread evenly over the board stays faint
    assert uniform < 0.2


def test_watching_a_single_night_to_its_end():
    def watch() -> Session:
        return Session(
            Seating.watch(makePolicy(GAME, Side.jack, "evasive"), makePolicy(GAME, Side.police, "heuristic")),
            1,
            singleNight=True,
        )

    c = Client(watch, "test", KeyBindings.load(), delay=0)
    for _ in steps(1000):
        if c.controller.session.over:
            break
        c.controller.tick()  # one move each time: no delay
        c.draw()
    assert c.controller.session.facts.night <= 1 and c.prompts.prompt() == outcomeLabel(
        present(c.controller.session.outcome)
    )
    press(c, "New game")
    assert not c.controller.session.over and c.controller.session.facts.night == 0


def test_closing_the_window_ends_the_loop_and_returns():
    c = client(lambda: Session(Seating.assistJack(), seed=4))
    pygame.event.post(pygame.event.Event(pygame.QUIT))
    c.run()  # returns: the program's main decides what comes next


# ---------- the keys file ----------


def test_the_repos_keys_file_binds_vim_like_keys():
    keys = KeyBindings.load()
    assert (keys.undo, keys.redo, keys.next, keys.cancel) == (pygame.K_u, pygame.K_r, pygame.K_SPACE, pygame.K_ESCAPE)


def test_the_keys_load_before_the_window_opens_without_a_warning():
    pygame.quit()
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # pygame warns when it looks up a key name before pygame.init()
        assert KeyBindings.load().undo == pygame.K_u


def test_a_keys_file_with_a_wrong_action_key_or_a_key_used_twice_is_refused(tmp_path):
    good = KeyBindings.file().read_text()
    for wrong, reason in (
        (good.replace('redo = "r"', 'redo = "nokey"'), "no key named 'nokey'"),
        (good.replace('redo = "r"', 'redo = "u"'), "redo and undo both use 'u'"),
        (good.replace("pause =", "paws ="), "unknown actions ['paws'], missing actions ['pause']"),
    ):
        file = tmp_path / "keys.toml"
        file.write_text(wrong)
        with pytest.raises(ValueError, match=re.escape(reason)):
            KeyBindings.load(file)


def test_a_rebound_key_presses_its_button(tmp_path):
    file = tmp_path / "keys.toml"
    file.write_text(KeyBindings.file().read_text().replace('undo = "u"', 'undo = "z"'))
    c = Client(lambda: Session(Seating.assistPolice(), seed=3), "test", KeyBindings.load(file), delay=0.6)
    c.controller.tick()
    click(c, present(c.controller.draft).candidates()[0])
    c.onKey(pygame.K_u)
    assert present(c.controller.draft).officers
    c.onKey(pygame.K_z)
    assert not present(c.controller.draft).officers


# ---------- one key for the likely move, and what's asked at the board ----------


def shownButton(c: Client, label: str):
    c.draw()
    return next(b for b in c.shown if b.label == label)


def test_space_reports_jacks_normal_move_the_most_common_report():
    c = client(lambda: Session(Seating.assistPolice(makePolicy(GAME, Side.police, "heuristic")), seed=3))
    enterSetup(c)
    assert c.prompts.prompt() == "What did Jack do?"
    normal = shownButton(c, "Jack made a normal move")
    assert normal.key == c.keys.next and normal.tone.value == "primary"
    c.onKey(c.keys.next)
    assert c.controller.session.sideToMove == Side.police and c.controller.session.played == 2  # the setup and the move


def test_the_suggested_declaration_is_its_own_button_on_space_with_no_play_suggested():
    c = client(lambda: Session(Seating.assistJack(makePolicy(GAME, Side.jack, "shortest_path")), seed=5))
    enterSetup(c)
    for _ in steps(400):
        if c.prompts.prompt() == "On your hideout: declare your escape?":
            break
        if c.controller.session.sideToMove == Side.jack:
            c.controller.playSuggested()
        else:
            click(c, c.controller.turn.targets()[-1])  # the police at the board: a crossing, or a spot searched
        c.controller.tick()
    suggested = describe(c.controller.session.suggestions()[0].command)
    c.draw()
    assert "Play suggested" not in [b.label for b in c.shown]
    assert shownButton(c, suggested).key == c.keys.next


def test_the_setup_shows_the_time_of_the_crime_at_its_step_with_its_keys_and_space_confirms():
    c = client(lambda: Session(Seating.assistPolice(), seed=3))
    d = present(c.controller.draft)
    assert not [b.label for b in c.shown if b.label in ("III", "Confirm setup")]  # nothing to pick yet
    for _ in steps():
        if d.step == SetupStep.time:
            break
        click(c, d.candidates()[0])
    c.draw()
    assert shownButton(c, "III").key == c.keys.times[2]
    c.onKey(c.keys.next)  # Confirm is shown, but not enabled before a time is picked
    assert c.controller.draft is d
    c.onKey(c.keys.times[2])
    assert d.timeOfCrime == 3
    c.onKey(c.keys.next)
    c.controller.tick()
    assert c.controller.draft is None and c.controller.session.phase != TurnPhase.setup


def test_a_left_click_searches_and_a_right_click_arrests_with_a_hint_while_arrests_are_allowed():
    c = client(lambda: Session(Seating.assistPolice(makePolicy(GAME, Side.police, "heuristic")), seed=3))
    enterSetup(c)
    press(c, "Jack made a normal move")
    for _ in steps():
        if c.controller.turn.canArrest():
            break
        press(c, "Play suggested")
    assert c.prompts.hint() == "Right-click a spot to arrest there"
    spot = next(command.at for command in c.controller.session.options() if isinstance(command, PoliceArrest))
    c.onRightClick(xy(spot))
    assert isinstance(c.controller.turn.awaitingResult, PoliceArrest) and not c.controller.turn.choices
    c.onKey(c.keys.cancel)
    c.onLeftClick(xy(spot))
    assert isinstance(c.controller.turn.awaitingResult, PoliceSearch) and not c.controller.turn.choices
    c.onKey(c.keys.nothing)  # an empty search: the officer searches on, and can't arrest now
    assert c.prompts.hint() is None
    c.onRightClick(xy(c.controller.turn.targets()[0]))  # a right click does nothing then
    assert c.controller.turn.awaitingResult is None


def test_a_wrong_times_list_in_the_keys_file_is_refused(tmp_path):
    file = tmp_path / "keys.toml"
    file.write_text(KeyBindings.file().read_text().replace('times = ["1", "2", "3", "4", "5"]', 'times = ["1", "2"]'))
    with pytest.raises(ValueError, match="a list of 5 keys"):
        KeyBindings.load(file)
    file.write_text(KeyBindings.file().read_text().replace('"5"]', '"u"]'))
    with pytest.raises(ValueError, match=re.escape("times 5 and undo both use 'u'")):
        KeyBindings.load(file)
