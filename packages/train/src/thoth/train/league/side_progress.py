from dataclasses import dataclass


@dataclass(frozen=True)
class SideProgress:
    """One population's part of the league's verdict, by AlphaStar's two
    measures of its main agents (progress.py): whether its newest mains rate
    above its older ones beyond noise (`rises`), and whether its main
    exploiters' wins against its main fell beyond noise (`falls`), each None
    while too few generations can tell; whether the latest main exploiter
    still exploited the main; and the summary's line saying so."""

    line: str
    rises: bool | None
    falls: bool | None
    exploited: bool
