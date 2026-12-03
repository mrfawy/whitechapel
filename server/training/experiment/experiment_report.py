"""The table that compares an experiment's networks (training/experiment/)."""

from statistics import mean

from training.experiment.copy_record import CopyRecord
from training.experiment.experiment_config import ExperimentConfig
from training.experiment.run_record import RunRecord
from training.imports import playerName


def experimentReport(config: ExperimentConfig, copies: list[CopyRecord], runs: list[RunRecord]) -> str:
    """One row per network, in the config's order: its size, its copy, and its
    runs' learning and yardstick rates (the mean over its seeds, and the range
    for the yardsticks), then what the columns mean."""
    copyOf = {c.network: c for c in copies}
    yardsticks = [f"Y{i + 1}" for i in range(len(config.yardsticks))]
    header = ["network", "weights", "copy (teacher) agrees", "runs", "start", "mean gain", "end gain", "fell"]
    rows = [header + yardsticks + ["min/run"]]
    for network in config.networks:
        copied = copyOf.get(network.name)
        if copied is None:
            rows.append([network.name, "", "not copied yet"])
            continue
        copyCell = f"{copied.rate:.0%} ({copied.teacherRate:.0%}) {copied.agreement:.0%}"
        row = [network.name, f"{copied.weights:,}", copyCell if copied.passed else copyCell + " FAILED"]
        own = [r for r in runs if r.network == network.name]
        if own:
            row += [
                f"{len(own)}/{len(config.seeds)}",
                f"{mean(r.start for r in own):.0%}",
                f"{mean(r.meanGain for r in own) * 100:+.0f}",
                f"{mean(r.end - r.start for r in own) * 100:+.0f}",
                f"{sum(r.end < r.start for r in own)}",
            ]
            for yardstick in config.yardsticks:
                rates = [r.yardsticks[yardstick] for r in own]
                row.append(f"{mean(rates):.0%} ({min(rates):.0%}-{max(rates):.0%})")
            row.append(f"{mean(r.trainMinutes + r.measureMinutes for r in own):.0f}")
        rows.append(row)
    widths = [max(len(row[i]) for row in rows if i < len(row)) for i in range(len(rows[0]))]
    table = ["  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=False)).rstrip() for row in rows]
    legend = [
        f"experiment {config.name}: {config.side.value} networks, each run {config.decisions:,} decisions against "
        f"{playerName(config.opponent)} from the network's copy, seeds {' '.join(map(str, config.seeds))}",
        "copy: the warm-up copy's win rate next to its teacher's, and how often it picks the teacher's move "
        "(FAILED: under the pass share, no runs)",
        f"start: the copy's rate against {playerName(config.opponent)} ({config.evalEpisodes} games); "
        "mean gain: the later evaluations' mean over it, in points; end gain: the last evaluation's; "
        "fell: runs that ended under their start",
        *(
            f"{label}: {playerName(spec)}, {config.yardstickGames} games with the run's last checkpoint "
            "(mean over the seeds, lowest-highest)"
            for label, spec in zip(yardsticks, config.yardsticks, strict=True)
        ),
    ]
    return "\n".join(table + [""] + legend)
