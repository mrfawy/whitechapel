from dataclasses import dataclass

from whitechapel.train.win_record import WinRecord


@dataclass(frozen=True)
class AgreementResult:
    """What the agreement probe found (agreement_probe.py): over its network's
    own games, per kind of the reference's move, the decisions and how many of
    them the network's likeliest move agreed with the reference's (a WinRecord:
    agreements over decisions)."""

    population: str
    reference: str
    games: int
    kinds: dict[str, WinRecord]

    def report(self) -> str:
        width = max([len(kind) for kind in self.kinds] + [len(ALL)])
        lines = [
            f"{self.population}: how often its likeliest move is {self.reference}'s, on its own positions "
            f"({self.games} games), by the kind of {self.reference}'s move (± two standard errors):"
        ]
        rows = [*sorted(self.kinds.items()), (ALL, sum(self.kinds.values(), WinRecord(0, 0)))]
        for kind, record in rows:
            estimate = record.estimate()
            lines.append(
                f"  {kind:{width}s}  {record.games:7d} decisions ({record.games / self.games:.1f} a game)  "
                f"agreed {estimate.value:.0%} ± {estimate.margin:.0%}"
            )
        return "\n".join(lines)


ALL = "all"  # the report's last row: every kind together
