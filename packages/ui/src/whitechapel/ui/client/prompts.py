from typing import TYPE_CHECKING

from whitechapel.env.commands.police_commands import PoliceSearch
from whitechapel.env.rl.side import Side
from whitechapel.play import Seat, TurnPhase
from whitechapel.play.labels import officerName, outcomeLabel, spot
from whitechapel.ui import palette
from whitechapel.ui.client.panel_line import PanelLine

if TYPE_CHECKING:
    from whitechapel.ui.client.client import Client

SEATS = {Seat.policy: "policy", Seat.human: "you", Seat.mirrored: "at the board"}


class Prompts:
    """What the panel says: the header (the game, the night, who acts, Jack's
    tokens) and the prompt, what to do now."""

    def __init__(self, client: "Client"):
        self.client = client

    def header(self) -> list[PanelLine]:
        s = self.client.session
        facts = s.facts
        night = f"Night {facts.night + 1} of 4" + ("  (double event)" if facts.night == 2 else "")
        lines = [PanelLine(self.client.title, palette.TEXT), PanelLine(night, palette.TEXT)]
        seat = s.seatToMove
        if seat is not None:
            jack = s.sideToMove == Side.jack
            who = "Jack" if jack or s.actor is None else officerName(s.actor)
            lines.append(PanelLine(f"To act: {who} ({SEATS[seat]})", palette.JACK if jack else palette.TEXT))
            tokens = f"Jack: {facts.movesLeft} moves left, coach {facts.coachLeft}, alley {facts.alleyLeft}"
            lines.append(PanelLine(tokens, palette.JACK))
        return lines

    def prompt(self) -> str:
        c, s = self.client, self.client.session
        if s.outcome is not None:
            return outcomeLabel(s.outcome)
        if c.draft is not None:
            return f"Night {s.facts.night + 1} setup: {c.draft.prompt()}"
        if c.watching:
            return "Paused" if c.paused else "Watching"
        pending = c.turn.awaitingResult or c.suggestedCheck()  # asked at the board
        if pending is not None:
            officer, at = officerName(pending.police.actorType), spot(pending.at)
            question = f"what's at {at}?" if isinstance(pending, PoliceSearch) else f"is Jack at {at}?"
            return f"{officer}: {question}"
        if c.turn.choices:
            return "Which move?"
        if s.sideToMove == Side.jack:
            return self.jackPrompt()
        return self.officerPrompt()

    def hint(self) -> str | None:
        """A line under the prompt: how to arrest, while an officer can."""
        c = self.client
        if c.watching or c.draft is not None or c.turn.awaitingResult is not None or c.turn.choices:
            return None
        return "Right-click a spot to arrest there" if c.turn.canArrest() else None

    def jackPrompt(self) -> str:
        s = self.client.session
        if s.seatToMove == Seat.mirrored:
            return "What did Jack do?"
        if s.phase == TurnPhase.jackDeclares:
            return "On your hideout: declare your escape?"
        if s.phase == TurnPhase.jackCoach:
            return "Coach: click the second leg"
        return "Your move: click a spot"

    def officerPrompt(self) -> str:
        s = self.client.session
        if s.actor is None:
            return ""
        officer = officerName(s.actor)
        clues = s.phase in (TurnPhase.policeClues, TurnPhase.policeSearching)
        if s.seatToMove == Seat.mirrored:  # an arrest is a right click (`hint`)
            return f"{officer}: click the {'spot searched' if clues else 'crossing moved to'}"
        if clues:
            return f"{officer}: click a spot to search"
        return f"{officer}: click a crossing to move to"
