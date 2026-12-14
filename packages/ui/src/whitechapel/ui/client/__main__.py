"""The pygame client (doc/rl-review.md R12).

    make play                      # the game packages/ui/config/play.toml describes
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

from whitechapel.agents import makePolicy
from whitechapel.core.config_arguments import parseWithConfig
from whitechapel.env.rl.side import Side
from whitechapel.env.rl.whitechapel_game import WhitechapelGame
from whitechapel.play import Seating, Session
from whitechapel.ui.client.client import Client
from whitechapel.ui.client.key_bindings import KeyBindings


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


def newSession(
    mode: str, jack: str | None, police: str | None, seed: int | None, greedy: bool, singleNight: bool
) -> Session:
    """A new game of `mode`, its policies made afresh (a trained one samples from its
    own generator, so each game starts it anew, as the same seed replays the same game)."""
    game = WhitechapelGame()
    jackPolicy = makePolicy(game, Side.jack, jack, greedy=greedy) if jack else None
    policePolicy = makePolicy(game, Side.police, police, greedy=greedy) if police else None
    if mode == "watch":
        if jackPolicy is None or policePolicy is None:
            raise ValueError("watching a game needs a policy for each side")
        return Session(Seating.watch(jackPolicy, policePolicy), seed, singleNight=singleNight)
    if mode == "police":
        return Session(Seating.assistPolice(policePolicy), seed)
    return Session(Seating.assistJack(jackPolicy), seed)


def main(argv: list[str] | None = None) -> None:
    args = parseArgs(argv)
    logging.basicConfig(format="%(message)s")
    logging.getLogger("whitechapel.play").setLevel(logging.INFO)  # a watched game's trace

    if args.mode == "watch":
        jack, police = args.jack or "shortest_path", args.police or "heuristic"
        title = f"watch: {jack} vs {police}"
    elif args.mode == "police":
        jack, police = None, args.police
        title = "assist the police" + (f" ({police})" if police else "")
    else:
        jack, police = args.jack, None
        title = "assist Jack" + (f" ({jack})" if jack else "")
    makeSession = partial(newSession, args.mode, jack, police, args.seed, args.greedy, args.single_night)
    try:
        client = Client(makeSession, title, KeyBindings.load(args.keys), args.delay)
    except ValueError as e:  # a wrong keys file, an unknown policy, or a checkpoint of the other side
        raise SystemExit(str(e)) from e
    client.run()


if __name__ == "__main__":
    main()
