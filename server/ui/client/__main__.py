"""The pygame client (doc/rl-review.md R12).

    make play                                                      # watch shortest_path Jack vs heuristic police
    make play JACK=training/deploy/mx/jack.pt NIGHT=1 GREEDY=1 SEED=3
    make play MODE=police SUGGEST=training/deploy/mx/police.pt     # assist the police at a board
    make play MODE=jack SUGGEST=training/deploy/mx/jack.pt         # assist Jack at a board
    uv run --group train --group ui python -m ui.client --help

watch: two policies (bots or checkpoints) play each other on the board; pause,
or step one move at a time. The console traces Jack's decisions and the result.
police: you play the police at a physical board and enter what Jack does there;
the police policy (optional) suggests your moves. jack: you play Jack and enter
what the police do; the Jack policy (optional) suggests your moves.
"""

import argparse
import logging
from functools import partial

from play import Session
from ui.client.client import Client


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["watch", "police", "jack"], default="watch")
    p.add_argument("--jack", default=None, help="Jack's policy, a bot name or a checkpoint .pt (watch: shortest_path)")
    p.add_argument(
        "--police",
        default=None,
        help="the police policy, a bot name or a checkpoint .pt (watch: heuristic)",
    )
    p.add_argument("--seed", type=int, default=None, help="game seed (watch: the random setup; drawn when not given)")
    p.add_argument("--delay", type=float, default=0.6, help="watch: seconds between moves")
    p.add_argument("--greedy", action="store_true", help="watch: trained policies take their most likely action")
    p.add_argument("--single-night", action="store_true", help="watch: stop after night 1 (as in stage 0)")
    args = p.parse_args(argv)
    logging.basicConfig(format="%(message)s")
    logging.getLogger("play").setLevel(logging.INFO)  # a watched game's trace

    if args.mode == "watch":
        jack, police = args.jack or "shortest_path", args.police or "heuristic"
        makeSession = partial(Session.watch, jack, police, args.seed, greedy=args.greedy, singleNight=args.single_night)
        title = f"watch: {jack} vs {police}"
    elif args.mode == "police":
        makeSession = partial(Session.assistPolice, args.police, args.seed)
        title = "assist the police" + (f" ({args.police})" if args.police else "")
    else:
        makeSession = partial(Session.assistJack, args.jack, args.seed)
        title = "assist Jack" + (f" ({args.jack})" if args.jack else "")
    try:
        client = Client(makeSession, title, args.delay)
    except ValueError as e:  # an unknown policy, or a checkpoint of the other side
        raise SystemExit(str(e)) from e
    client.run()


if __name__ == "__main__":
    main()
