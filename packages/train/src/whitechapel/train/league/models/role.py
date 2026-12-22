from enum import Enum


class Role(str, Enum):
    """A trained network's job in the league (doc/rl-review.md R6.3, after
    AlphaStar's league). The registry stores a role by its member name, so
    the names stay; the values are the labels the logs and standings show.

    Each against its opponents: the other population in an asymmetric game,
    its own in a symmetric one (core/population.py).
    main: the population's lineage, continued every generation and never
    reset, trained against the opponents' current main, their Nash mix and
    the players it does worst against; its snapshots are what gets deployed.
    exploiter: the main exploiter, trained against the opponents' new main
    to find its weaknesses; it joins once it has exploited that main (or
    after a timeout) and then resets to the base network.
    leagueExploiter: trained against the opponents' Nash mix, to find what
    no member beats; it joins after every run and then resets with some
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
        """What a run's name adds for this role (league-<name>-g<n><suffix>-<population>)."""
        return {Role.main: "", Role.exploiter: "-exploiter", Role.leagueExploiter: "-league-exploiter"}[self]
