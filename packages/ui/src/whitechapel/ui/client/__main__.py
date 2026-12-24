"""The pygame client (doc/rl-review.md R12).

    make play                      # the game packages/ui/config/play.toml describes
    make play ARGS="--seed 3"      # a flag for this game only, over the file's
    make play ARGS=--no-record     # the same, its games not recorded as traces
    make replay TRACE=<trace> GAME=<n>   # a traced game played again on the board
    uv run python -m whitechapel.ui.client --replay <trace> --game <n>   # the same

watch: two policies (bots or checkpoints) play each other on the board; pause,
or step one move at a time. The console traces Jack's decisions and the result.
police: you play the police at a physical board and enter what Jack does there;
the police policy (optional) suggests your moves. jack: you play Jack and enter
what the police do; the Jack policy (optional) suggests your moves.
replay: --replay <trace> --game <n> watches game n of a trace (doc/telemetry.md)
again as it was played: its seed, and each side's recorded moves; then as
watch (pause, step, undo and redo, the belief). The trace is its base path
(.../traces/eval-49152) or either of its files; `uv run traces <trace>` lists
its games. --mode, --jack, --police, --seed and --single-night are the trace's.
record: every game played or watched is written as a trace when it ends
(training/play/traces/<YYYYMMDD-HHMMSS>, doc/telemetry.md), unless --no-record;
a game with a mirrored seat isn't (the engine doesn't play it as the env), nor
a replay. `uv run traces training/play/traces` lists them; --replay watches one.
"""

import argparse
import logging
from pathlib import Path

from whitechapel.agents import paths
from whitechapel.core.config_arguments import parseWithConfig
from whitechapel.ui.client.client import Client
from whitechapel.ui.client.client_mode import ClientMode
from whitechapel.ui.client.game_choice import GameChoice
from whitechapel.ui.client.key_bindings import KeyBindings
from whitechapel.ui.client.replay_choice import ReplayChoice

DELAY = 0.6  # watch: seconds between moves


def parseArgs(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--mode",
        type=ClientMode,
        choices=list(ClientMode),
        default=ClientMode.watch,
        help="watch a game, or play the police (or Jack) at a physical board with --police (or --jack) suggesting",
    )
    p.add_argument("--jack", default=None, help="Jack's policy, a bot name or a checkpoint .pt (watch: required)")
    p.add_argument("--police", default=None, help="the police policy, a bot name or a checkpoint .pt (watch: required)")
    p.add_argument("--seed", type=int, default=None, help="game seed (watch: the random setup; drawn when not given)")
    p.add_argument("--delay", type=float, default=DELAY, help="watch: seconds between moves")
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
        "--replay",
        type=Path,
        default=None,
        help="watch a traced game again: the trace (its base path or either of its files), with --game",
    )
    p.add_argument("--game", type=int, default=None, help="replay: the game's number in the trace (from 0)")
    p.add_argument(
        "--record",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="write each game played or watched as a trace when it ends, in training/play/traces/ (not a replay)",
    )
    p.add_argument(
        "--keys",
        type=Path,
        default=None,
        help="the keys file: a key name for each action (default: ui/client/keys.toml)",
    )
    return parseWithConfig(p, argv)


def chosen(args: argparse.Namespace) -> GameChoice | ReplayChoice:
    """The game the arguments open: a traced one with --replay, else the mode's."""
    if args.replay is None and args.game is not None:
        raise ValueError("--game is a game of the trace --replay names")
    if args.replay is not None:
        if args.game is None:
            raise ValueError("--replay needs --game: the number of the trace's game to watch")
        return ReplayChoice.load(args.replay, args.game)
    return GameChoice(ClientMode(args.mode), args.jack, args.police, args.seed, args.greedy, args.single_night)


def main(argv: list[str] | None = None) -> None:
    args = parseArgs(argv)
    logging.basicConfig(format="%(message)s")
    logging.getLogger("whitechapel.play").setLevel(logging.INFO)  # a watched game's trace
    try:
        choice = chosen(args)
        recorder = choice.recorder(paths.PLAY_TRACES) if args.record else None
        client = Client(
            choice.newSession, choice.title, KeyBindings.load(args.keys), delay=args.delay, recorder=recorder
        )
        client.run()
    # a wrong keys file, an unknown policy, a checkpoint of the other side, a missing one; a trace
    # that isn't one, of another version, or that the game doesn't follow (RecordedPolicy)
    except ValueError as e:
        raise SystemExit(str(e)) from e


if __name__ == "__main__":
    main()
