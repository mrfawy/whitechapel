from enum import Enum

from whitechapel.core.policy import Policy
from whitechapel.play import Seating


class ClientMode(str, Enum):
    """What the person opens the client for (`--mode`)."""

    watch = "watch"  # two policies play each other
    police = "police"  # the person plays the police at a physical board
    jack = "jack"  # the person plays Jack at a physical board

    def seating(self, jackPolicy: Policy | None, policePolicy: Policy | None) -> Seating:
        """Who sits where; watching needs a policy for each side (ValueError)."""
        if self == ClientMode.police:
            return Seating.assistPolice(policePolicy)
        if self == ClientMode.jack:
            return Seating.assistJack(jackPolicy)
        if jackPolicy is None or policePolicy is None:
            raise ValueError("watching a game needs a policy for each side: set jack and police (--jack, --police)")
        return Seating.watch(jackPolicy, policePolicy)

    def title(self, jack: str | None, police: str | None) -> str:
        """The window's title, naming the policies that play or suggest."""
        if self == ClientMode.watch:
            return f"watch: {jack} vs {police}"
        if self == ClientMode.police:
            return "assist the police" + (f" ({police})" if police else "")
        return "assist Jack" + (f" ({jack})" if jack else "")
