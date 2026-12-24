from dataclasses import dataclass

from whitechapel.telemetry.probe_result import ProbeResult

FIGURES = ("rank", "spots", "oneOfN")  # a SpotScores summary's figures that are headline numbers


@dataclass(frozen=True)
class JackSpotResult(ProbeResult):
    """The `jack-spot` probe's answer, at the police's positions where Jack's
    spot is known: for their belief, and for their network's `jack_spot` head
    (None: no police player of the trace has one), a SpotScores summary
    (env/rl/probes/spot_scores.py: positions, mean rank, spots weighted, one of
    N), over the whole trace and per night (numbered from 1)."""

    belief: dict[str, float] | None
    head: dict[str, float] | None
    nights: dict[str, dict[str, dict[str, float] | None]]

    def numbers(self) -> dict[str, float]:
        """Each source's rank, spots and one of N, as "<belief or head>:<figure>"."""
        numbers: dict[str, float] = {}
        for source, summary in (("belief", self.belief), ("head", self.head)):
            numbers |= {f"{source}:{figure}": summary[figure] for figure in FIGURES if summary is not None}
        return numbers

    def text(self) -> str:
        head = _figures(self.head) if self.head is not None else "none (no police player with auxiliary heads)"
        nights = "; ".join(f"night {night}: {_figures(sources['belief'])}" for night, sources in self.nights.items())
        belief = _figures(self.belief)
        return f"Jack's spot, for the police's belief: {belief}; for their head: {head}. By night: {nights}."


def _figures(summary: dict[str, float] | None) -> str:
    if summary is None:
        return "no position"
    return (
        f"rank {summary['rank']:.1f} among {summary['spots']:.1f} spots weighted, "
        f"one of {summary['oneOfN']:.1f} (over {int(summary['positions'])} positions)"
    )
