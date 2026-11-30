"""Compare network architectures on one warm-up stage (doc/rl-review.md R3).

Each network learns the stage from scratch, for the whole budget, once per
seed; the table gives the decisions it took to reach the stage's pass mark, its
best and final win rates, and its speed. Everything else is the same.

    make compare SIDE=jack STAGE=nights-random NETS="gnn gat" SEEDS="0 1" BUDGET=60000
    uv run --group train python -m training.compare --help
"""

import argparse
import time
from pathlib import Path
from typing import List, Optional, Tuple

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from rl.networks import NetworkSpec
from rl.policies import make
from rl.side import Side
from training import train
from training.curriculum.stages import STAGES


def curve(run: str) -> List[Tuple[int, float]]:
    """(decisions, win rate) at each of a run's evaluations, from its TensorBoard log."""
    events = EventAccumulator(str(train.TB_LOGS / run))
    events.Reload()
    return [(e.step, e.value) for e in events.Scalars("eval/win_rate")]


def decisionsToPass(points: List[Tuple[int, float]], passAt: float) -> Optional[int]:
    return next((step for step, rate in points if rate >= passAt), None)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--side", choices=[s.value for s in STAGES], default="jack")
    p.add_argument("--stage", required=True, help="a warm-up stage of that side (training/curriculum/stages.py)")
    p.add_argument("--nets", nargs="+", default=["gnn", "gat"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    p.add_argument("--budget", type=int, default=60_000, help="decisions per run")
    p.add_argument("--epoch", type=int, default=5_000, help="decisions between evaluations")
    p.add_argument("--envs", type=int, default=7)
    p.add_argument("--eval-episodes", type=int, default=40)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--layers", type=int, default=3)
    args = p.parse_args(argv)

    side = Side(args.side)
    stage = next((s for s in STAGES[side] if s.name == args.stage), None)
    if stage is None:
        raise SystemExit(f"no {side.value} stage {args.stage!r}; choose from {[s.name for s in STAGES[side]]}")
    lines = [f"{side.value} {stage.name}: vs {stage.opponent}, {stage.episode}"
             + (f", fixed game {stage.fixedSeed}" if stage.fixedSeed is not None else "")
             + f"; pass at {stage.passAt:.0%}; {args.budget:,} decisions per run, hidden {args.hidden}, "
             f"{args.layers} layers"]
    results = {net: [] for net in args.nets}
    for net in args.nets:
        for seed in args.seeds:
            argv = ["--side", side.value, "--opponent", stage.opponent, "--episode", stage.episode,
                    "--decisions", str(args.budget), "--epoch", str(args.epoch), "--envs", str(args.envs),
                    "--eval-episodes", str(args.eval_episodes), "--full-budget", "--pass-at", str(stage.passAt),
                    "--seed", str(seed)] + NetworkSpec(net, args.hidden, args.layers).trainArgs()
            if stage.fixedSeed is not None:
                argv += ["--fixed-seed", str(stage.fixedSeed)]
            start = time.time()
            result = train.run(train.parseArgs(argv), make(side.opponent, stage.opponent),
                               runPrefix=f"compare-{stage.name}-{net}-s{seed}")
            seconds = time.time() - start
            points = curve(result.run)
            reached = decisionsToPass(points, stage.passAt)
            results[net].append((reached, result.bestRate, points[-1][1], args.budget / seconds))
            lines.append(f"  {net} seed {seed}: pass at {reached if reached is not None else '-'} decisions, "
                         f"best {result.bestRate:.0%}, final {points[-1][1]:.0%}, {args.budget / seconds:.0f} decisions/s; "
                         "curve " + " ".join(f"{rate:.0%}" for _, rate in points))
            print(lines[-1], flush=True)
    lines.append(f"{'net':6} {'passed':>7} {'decisions to pass':>18} {'best':>6} {'final':>6} {'decisions/s':>12}")
    for net, runs in results.items():
        reached = [r[0] for r in runs if r[0] is not None]
        mean = f"{sum(reached) / len(reached):,.0f}" if reached else "-"
        lines.append(f"{net:6} {len(reached):>3} of {len(runs)} {mean:>18} {sum(r[1] for r in runs) / len(runs):6.0%} "
                     f"{sum(r[2] for r in runs) / len(runs):6.0%} {sum(r[3] for r in runs) / len(runs):12.0f}")
    report = "\n".join(lines)
    out = Path(train.TB_LOGS).parent / f"compare-{side.value}-{stage.name}.txt"
    out.write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
