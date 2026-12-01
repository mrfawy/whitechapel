"""The pygame client (doc/rl-review.md R12).

    make play MODE=watch JACK=evasive POLICE=heuristic
    make play MODE=police POLICE=training/deploy/mx/police.pt     # assist the police at a board
    make play MODE=jack JACK=training/deploy/mx/jack.pt           # assist Jack at a board
    uv run --group train --group ui python -m ui.client --help

watch: two policies play each other. police: you play the police at a physical
board and enter what Jack does there; the police policy (optional) suggests your
moves. jack: you play Jack and enter what the police do; the Jack policy
(optional) suggests your moves.
"""

import argparse
from functools import partial

from play import Session
from ui.client.client import Client


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["watch", "police", "jack"], default="watch")
    p.add_argument("--jack", default=None, help="Jack policy: a bot name or a checkpoint .pt (watch: required)")
    p.add_argument("--police", default=None, help="police policy: a bot name or a checkpoint .pt (watch: required)")
    p.add_argument("--seed", type=int, default=None, help="game seed (watch: the random setup)")
    p.add_argument("--delay", type=float, default=0.6, help="watch: seconds between moves")
    args = p.parse_args(argv)

    if args.mode == "watch":
        jack, police = args.jack or "shortest_path", args.police or "heuristic"
        makeSession = partial(Session.watch, jack, police, args.seed)
        title = f"watch: {jack} vs {police}"
    elif args.mode == "police":
        makeSession = partial(Session.assistPolice, args.police, args.seed)
        title = "assist the police" + (f" ({args.police})" if args.police else "")
    else:
        makeSession = partial(Session.assistJack, args.jack, args.seed)
        title = "assist Jack" + (f" ({args.jack})" if args.jack else "")
    Client(makeSession, title, args.delay).run()


if __name__ == "__main__":
    main()
