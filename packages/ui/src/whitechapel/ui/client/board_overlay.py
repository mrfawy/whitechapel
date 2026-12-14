import pygame

from whitechapel.env.components.track.actor_type import OFFICERS
from whitechapel.play.suggestion import Suggestion
from whitechapel.ui import palette
from whitechapel.ui.client.setup_draft import SetupDraft
from whitechapel.ui.client.turn_input import TurnInput
from whitechapel.ui.geometry import xy
from whitechapel.ui.marks import CLICKABLE, CRIME_TONIGHT, HIDEOUT, RANK_BOX, SUGGESTION, TOP_SUGGESTION, officerToken
from whitechapel.ui.text_style import TextStyle

DRAFT_OFFICER = 12  # an officer's token radius in a setup being clicked in
RANK_OFFSET = 17  # a suggestion's rank sits up and right of its ring


class BoardOverlay:
    """What the client draws over the board for the person at it: the places to
    click (violet rings), the policy's suggestions (white rings with their rank,
    as listed in the panel), the search or arrest waiting for its result, and a
    night's setup as it's clicked in."""

    def __init__(self, screen: pygame.Surface):
        self.screen = screen

    def drawTurn(self, turn: TurnInput, suggestions: list[Suggestion]) -> None:
        """The person's turn: where they can click, and what the policy suggests."""
        for loc in turn.targets():
            CLICKABLE.draw(self.screen, xy(loc))
        for rank, tip in reversed(list(enumerate(suggestions, start=1))):  # the best on top
            target = TurnInput.target(tip.command)
            if target is not None:
                self._suggestion(rank, xy(target))

    def drawPending(self, turn: TurnInput) -> None:
        """The search or arrest waiting for its result, if any."""
        if turn.awaitingResult is not None:
            TOP_SUGGESTION.draw(self.screen, xy(turn.awaitingResult.at))

    def drawDraft(self, draft: SetupDraft) -> None:
        """A night's setup so far: the officers placed, the murder spots, the hideout, and where the next goes."""
        for loc in draft.candidates():
            CLICKABLE.draw(self.screen, xy(loc))
        for officer, loc in zip(OFFICERS, draft.officers, strict=False):
            officerToken(self.screen, officer, xy(loc), DRAFT_OFFICER)
            self._number(str(officer.number), xy(loc))
        for loc in draft.murders:
            CRIME_TONIGHT.draw(self.screen, xy(loc))
        if draft.hideout is not None:
            HIDEOUT.draw(self.screen, xy(draft.hideout))

    def _suggestion(self, rank: int, center: tuple[int, int]) -> None:
        """A suggestion's ring, the first thicker, with its rank."""
        (TOP_SUGGESTION if rank == 1 else SUGGESTION).draw(self.screen, center)
        corner = (center[0] + RANK_OFFSET, center[1] - RANK_OFFSET)
        RANK_BOX.draw(self.screen, corner)
        self._number(str(rank), corner)

    def _number(self, text: str, center: tuple[int, int]) -> None:
        number = TextStyle.markNumber.render(text, palette.WHITE)
        self.screen.blit(number, number.get_rect(center=center))
