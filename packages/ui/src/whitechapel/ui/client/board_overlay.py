import pygame

from whitechapel.env.components.track.actor_type import OFFICERS
from whitechapel.play.labels import officerNumber
from whitechapel.play.officer_colors import OFFICER_COLORS
from whitechapel.play.suggestion import Suggestion
from whitechapel.ui import palette
from whitechapel.ui.assets import font
from whitechapel.ui.client.setup_draft import SetupDraft
from whitechapel.ui.client.turn_input import TurnInput
from whitechapel.ui.geometry import xy
from whitechapel.ui.shapes import circleAlpha, marker, ring


class BoardOverlay:
    """What the client draws over the board for the person at it: the places to
    click (violet rings), the policy's suggestions (white rings with their rank,
    as listed in the panel), the search or arrest waiting for its result, and a
    night's setup as it's clicked in."""

    def __init__(self, screen: pygame.Surface):
        self.screen = screen

    def drawTurn(self, turn: TurnInput, suggestions: list[Suggestion]):
        """The person's turn: where they can click, and what the policy suggests."""
        for loc in turn.targets():
            ring(self.screen, palette.CLICKABLE, xy(loc), 13)
        for rank, tip in reversed(list(enumerate(suggestions, start=1))):  # the best on top
            target = TurnInput.target(tip.command)
            if target is None:
                continue
            x, y = xy(target)
            ring(self.screen, palette.SUGGESTED, (x, y), 18 if rank == 1 else 15, width=4 if rank == 1 else 2)
            marker(self.screen, palette.LABEL_BOX, (x + 17, y - 17), 9, outline=palette.OUTLINE_LIGHT)
            num = font(20, True).render(str(rank), True, palette.WHITE)
            self.screen.blit(num, num.get_rect(center=(x + 17, y - 17)))

    def drawPending(self, turn: TurnInput):
        """The search or arrest waiting for its result, if any."""
        if turn.awaitingResult is not None:
            ring(self.screen, palette.SUGGESTED, xy(turn.awaitingResult.at), 18, width=4)

    def drawDraft(self, draft: SetupDraft):
        """A night's setup so far: the officers placed, the murder spots, the hideout, and where the next goes."""
        for loc in draft.candidates():
            ring(self.screen, palette.CLICKABLE, xy(loc), 13)
        for officer, loc in zip(OFFICERS, draft.officers, strict=False):
            color = pygame.Color(OFFICER_COLORS[officer])
            circleAlpha(self.screen, (color.r, color.g, color.b, 230), xy(loc), 12)
            num = font(20, True).render(officerNumber(officer), True, palette.WHITE)
            self.screen.blit(num, num.get_rect(center=xy(loc)))
        for loc in draft.murders:
            marker(self.screen, palette.CRIME, xy(loc), 11, outline=palette.OUTLINE_LIGHT)
        if draft.hideout is not None:
            marker(self.screen, palette.HIDEOUT, xy(draft.hideout), 11, outline=palette.OUTLINE_LIGHT)
