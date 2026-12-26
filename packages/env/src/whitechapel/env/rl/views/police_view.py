from whitechapel.env.components.track.belief.police_belief import PoliceBelief
from whitechapel.env.rl.views.public_view import PublicView


class PoliceView(PublicView):
    """What the police know: the public view, and their belief about Jack,
    which is built from it alone (components/track/belief/). Never where Jack
    is or where his hideout is."""

    def belief(self) -> PoliceBelief:
        return self._game.trackingFacade.belief
