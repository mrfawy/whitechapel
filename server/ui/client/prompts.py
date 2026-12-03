from typing import TYPE_CHECKING

from commands.police_commands import PoliceSearch
from play import Phase, Seat
from play.labels import officerName, outcomeLabel, spot
from rl.side import Side
from ui import palette
from ui.client.panel_line import PanelLine

if TYPE_CHECKING:
    from ui.client.client import Client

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
        pending = c.turn.awaitingResult
        if pending is not None:
            what = "search" if isinstance(pending, PoliceSearch) else "arrest"
            return f"What did the {what} at {spot(pending.at)} find?"
        if c.turn.choices:
            return "Which move?"
        check = c.suggestedCheck()
        if check is not None:  # the suggested search or arrest, to ask about at the board
            at = spot(check.at)
            return f"What's at {at}?" if isinstance(check, PoliceSearch) else f"Is Jack at {at}?"
        if s.sideToMove == Side.jack:
            return self.jackPrompt()
        return self.officerPrompt()

    def jackPrompt(self) -> str:
        s = self.client.session
        if s.seatToMove == Seat.mirrored:
            return "What did Jack do?"
        if s.phase == Phase.jackDeclares:
            return "On your hideout: declare your escape?"
        if s.phase == Phase.jackCoach:
            return "Coach: click the second leg"
        return "Your move: click a spot"

    def officerPrompt(self) -> str:
        s = self.client.session
        if s.actor is None:
            return ""
        officer = officerName(s.actor)
        clues = s.phase in (Phase.policeClues, Phase.policeSearching)
        if s.seatToMove == Seat.mirrored:
            return f"Enter {officer}'s {'search or arrest: click the spot' if clues else 'move: click the crossing'}"
        if clues:
            return f"{officer}: click a spot to {'search' if s.phase == Phase.policeSearching else 'search or arrest'}"
        return f"{officer}: click a crossing to move to"
