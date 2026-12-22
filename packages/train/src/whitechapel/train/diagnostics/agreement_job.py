from dataclasses import dataclass

from whitechapel.train.diagnostics.probe_games import ProbeGames


@dataclass(frozen=True)
class AgreementJob:
    """An agreement probe (agreement_probe.py): the games its network plays,
    and the reference player it is compared with (a spec: a teacher's
    checkpoint, or a bot's name)."""

    games: ProbeGames
    reference: str
