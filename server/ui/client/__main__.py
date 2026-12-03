"""The pygame client (doc/rl-review.md R12).

    make play                      # the game config/play.toml describes
    make play ARGS="--seed 3"      # a flag for this game only, over the file's

watch: two policies (bots or checkpoints) play each other on the board; pause,
or step one move at a time. The console traces Jack's decisions and the result.
police: you play the police at a physical board and enter what Jack does there;
the police policy (optional) suggests your moves. jack: you play Jack and enter
what the police do; the Jack policy (optional) suggests your moves.
"""

import argparse
import logging
from functools import partial
from pathlib import Path

from cli.config_arguments import parseWithConfig
from play import Session
from ui.client.client import Client
from ui.client.key_bindings import KeyBindings


def parseArgs(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--mode",
        choices=["watch", "police", "jack"],
        default="watch",
        help="watch a game, or play the police (or Jack) at a physical board with --police (or --jack) suggesting",
    )
    p.add_argument("--jack", default=None, help="Jack's policy, a bot name or a checkpoint .pt (watch: shortest_path)")
    p.add_argument(
        "--police",
        default=None,
        help="the police policy, a bot name or a checkpoint .pt (watch: heuristic)",
    )
    p.add_argument("--seed", type=int, default=None, help="game seed (watch: the random setup; drawn when not given)")
    p.add_argument("--delay", type=float, default=0.6, help="watch: seconds between moves")
    p.add_argument(
        "--greedy",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="watch: trained policies take their most likely action",
    )
    p.add_argument(
        "--single-night",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="watch: stop after night 1 (as in stage 0)",
    )
    p.add_argument(
        "--keys",
        type=Path,
        default=None,
        help="the keys file: a key name for each action (default: ui/client/keys.toml)",
    )
    return parseWithConfig(p, argv)


def main(argv: list[str] | None = None) -> None:
    args = parseArgs(argv)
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
        client = Client(makeSession, title, KeyBindings.load(args.keys), args.delay)
    except ValueError as e:  # a wrong keys file, an unknown policy, or a checkpoint of the other side
        raise SystemExit(str(e)) from e
    client.run()


if __name__ == "__main__":
    main()
