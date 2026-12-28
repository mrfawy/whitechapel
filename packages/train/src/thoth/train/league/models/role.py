from enum import Enum


class Role(str, Enum):
    """A trained network's job in the league (after
    AlphaStar's league). The registry stores a role by its member name, so
    the names stay; the values are the labels the logs and standings show.

    main: the side's lineage, continued every generation and never reset,
    trained against the other side's current main, its players by how hard
    each is for it (PFSP) and the players it does worse against than on
    average; its snapshots are what gets deployed.
    exploiter: the main exploiter, trained against the other side's new main
    to find its weaknesses; it joins once it has exploited that main (or
    after a timeout) and then resets to the base network.
    leagueExploiter: trained against the other side's players (PFSP), to find
    what no member beats; it joins after every run and then resets with some
    probability."""

    main = "main"
    exploiter = "main exploiter"
    leagueExploiter = "league exploiter"

    @property
    def tag(self) -> str:
        """The role in TensorBoard tags: main, main_exploiter, league_exploiter."""
        return self.value.replace(" ", "_")

    @property
    def runSuffix(self) -> str:
        """What a run's name adds for this role (league-<name>-g<n><suffix>-<side>)."""
        return {Role.main: "", Role.exploiter: "-exploiter", Role.leagueExploiter: "-league-exploiter"}[self]
