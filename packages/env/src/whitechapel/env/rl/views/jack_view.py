from whitechapel.env.components.graph.jack_location import JackLocation
from whitechapel.env.rl.views.public_view import PublicView


class JackView(PublicView):
    """What Jack knows: the public view, and what only he knows: where he is,
    where his hideout is, and whether he is halfway through a coach move."""

    def location(self) -> JackLocation | None:
        return self._game.trackingFacade.jackLocation()

    def hideout(self) -> JackLocation | None:
        return self._game.trackingFacade.hideout()

    def coachInProgress(self) -> bool:
        return self._game.trackingFacade.coachInProgress()
