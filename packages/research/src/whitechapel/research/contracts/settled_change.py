from dataclasses import dataclass

SETTLED = ("kept", "discarded")  # what the crew can make of a change it tried


@dataclass(frozen=True)
class SettledChange:
    """The crew's call on a change it tried (its commit): kept, or discarded
    (and reverted by the crew), with why: the verdicts and findings it rests on."""

    commit: str
    status: str
    why: str

    def __post_init__(self):
        if self.status not in SETTLED:
            raise ValueError(f"a change is settled as one of {', '.join(SETTLED)}, not {self.status!r}")
