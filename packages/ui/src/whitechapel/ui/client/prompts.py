from collections.abc import Callable

from whitechapel.env.commands.police_commands import PoliceSearch
from whitechapel.env.components.track.nights import NIGHTS
from whitechapel.env.rl.side import Side
from whitechapel.play import Seat, TurnPhase
from whitechapel.play.labels import officerName, outcomeLabel, spot
from whitechapel.ui import palette
from whitechapel.ui.client.controller import Controller
from whitechapel.ui.client.input_stage import InputStage
from whitechapel.ui.client.panel_line import PanelLine

SEATS = {Seat.policy: "policy", Seat.human: "you", Seat.mirrored: "at the board"}
JACK_PROMPTS = {
    TurnPhase.jackDeclares: "On your hideout: declare your escape?",
    TurnPhase.jackCoach: "Coach: click the second leg",
}


class Prompts:
    """What the panel says: the header (the game, the night, who acts, Jack's
    tokens) and the prompt, what to do now (one per input stage)."""

    def __init__(self, controller: Controller, title: str):
        self.controller, self.title = controller, title
        self._byStage: dict[InputStage, Callable[[], str]] = {
            InputStage.over: self._over,
            InputStage.setup: self._setup,
            InputStage.watching: lambda: "Paused" if controller.paused else "Watching",
            InputStage.awaitingResult: self._question,
            InputStage.boardCheck: self._question,
            InputStage.choosing: lambda: "Which move?",
            InputStage.turn: self._turn,
        }

    def header(self) -> list[PanelLine]:
        s = self.controller.session
        facts = s.facts
        night = f"Night {facts.night + 1} of {len(NIGHTS)}" + (
            "  (double event)" if NIGHTS[facts.night].doubleEvent else ""
        )
        lines = [PanelLine(self.title, palette.TEXT), PanelLine(night, palette.TEXT)]
        seat = s.seatToMove
        if seat is not None:
            jack = s.sideToMove == Side.jack
            who = "Jack" if jack or s.actor is None else officerName(s.actor)
            lines.append(PanelLine(f"To act: {who} ({SEATS[seat]})", palette.JACK if jack else palette.TEXT))
            tokens = f"Jack: {facts.movesLeft} moves left, coach {facts.coachLeft}, alley {facts.alleyLeft}"
            lines.append(PanelLine(tokens, palette.JACK))
        return lines

    def prompt(self) -> str:
        return self._byStage[self.controller.stage]()

    def hint(self) -> str | None:
        """A line under the prompt: how to arrest, while an officer can."""
        c = self.controller
        if c.stage not in (InputStage.turn, InputStage.boardCheck) or not c.turn.canArrest():
            return None
        return "Right-click a spot to arrest there"

    def _over(self) -> str:
        outcome = self.controller.session.outcome
        return outcomeLabel(outcome) if outcome is not None else ""

    def _setup(self) -> str:
        c = self.controller
        return f"Night {c.session.facts.night + 1} setup: {c.draft.prompt()}" if c.draft is not None else ""

    def _question(self) -> str:
        """The search or arrest whose result is asked at the board."""
        c = self.controller
        pending = c.turn.awaitingResult or c.suggestedCheck()
        if pending is None:
            return ""
        officer, at = officerName(pending.police.actorType), spot(pending.at)
        question = f"what's at {at}?" if isinstance(pending, PoliceSearch) else f"is Jack at {at}?"
        return f"{officer}: {question}"

    def _turn(self) -> str:
        return self._jack() if self.controller.session.sideToMove == Side.jack else self._officer()

    def _jack(self) -> str:
        s = self.controller.session
        if s.seatToMove == Seat.mirrored:
            return "What did Jack do?"
        return JACK_PROMPTS.get(s.phase, "Your move: click a spot")

    def _officer(self) -> str:
        s = self.controller.session
        if s.actor is None:
            return ""
        officer = officerName(s.actor)
        clues = s.phase.officerChecks
        if s.seatToMove == Seat.mirrored:  # an arrest is a right click (`hint`)
            return f"{officer}: click the {'spot searched' if clues else 'crossing moved to'}"
        if clues:
            return f"{officer}: click a spot to search"
        return f"{officer}: click a crossing to move to"
