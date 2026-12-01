"""Watch one game on the pygame board: scripted policies or trained checkpoints.

    make watch                                              # shortest_path Jack vs random police
    make watch JACK=training/checkpoints/<run>/best.pt NIGHT=1 SEED=3
    uv run --group train --group ui python -m training.watch --help

Each side is a policy (rl/policies): a scripted one by name or a checkpoint (.pt). The board
shows Jack, the officers, the police's location belief (red) and hideout belief
(green). The console prints one line per Jack decision and the outcome.
"""

import argparse
import random
import time

from rl.env import WhitechapelEnv
from rl.game_facts import hideoutSpot, jackSpot
from rl.policies import Policy, make
from rl.side import Side
from training.metric import Metric


def player(side: Side, spec: str, greedy: bool) -> Policy:
    try:
        policy = make(side, spec, greedy=greedy)
    except ValueError as e:
        raise SystemExit(str(e)) from e
    meta = getattr(policy, "meta", None)
    extra = ""
    if meta:
        metric = Metric(meta.get("metric", Metric.win.value))
        extra = f" (run {meta.get('run')}, {metric.value} rate {meta.get(metric.rateKey, 0):.0%})"
    print(f"{side.value}: {policy.name}{extra}")
    return policy


def describe(env: WhitechapelEnv, action: int) -> str:
    enc = env.encoding
    if action == enc.DECLARE:
        return "declares his escape"
    if action == enc.SKIP:
        return "stays silent on his hideout"
    to = env.game.graphFacade.getAllSpots()[enc.jackMoveSpot(action)].id
    return f"{enc.jackMoveKind(action).value} move to {to}"


def wait(env: WhitechapelEnv, seconds: float):
    """Pause, redrawing so the window stays responsive."""
    end = time.time() + seconds
    while time.time() < end:
        env.render()
        time.sleep(0.03)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--jack", default="shortest_path", help="Jack policy name or checkpoint .pt")
    p.add_argument("--police", default="random", help="police policy name or checkpoint .pt")
    p.add_argument("--seed", type=int, default=None, help="game seed (default: random)")
    p.add_argument("--single-night", action="store_true", help="stop after night 1 (as in stage 0)")
    p.add_argument(
        "--delay", type=float, default=0.6, help="seconds to pause after every action (Jack's and each officer's)"
    )
    p.add_argument("--hold", type=float, default=5.0, help="seconds to keep the final board on screen")
    p.add_argument("--greedy", action="store_true", help="trained policies take their most likely action")
    p.add_argument("--no-render", action="store_true", help="console only, no window")
    args = p.parse_args()

    seed = args.seed if args.seed is not None else random.randrange(10_000)
    players = {
        Side.jack: player(Side.jack, args.jack, args.greedy),
        Side.police: player(Side.police, args.police, args.greedy),
    }
    env = WhitechapelEnv(singleNight=args.single_night, render_mode=None if args.no_render else "human")
    env.reset(seed=seed)
    rng = random.Random(seed)
    tf = env.game.trackingFacade
    spots = env.game.graphFacade.getAllSpots()
    print(f"seed {seed}: hideout {spots[hideoutSpot(env.game)].id}, crime scene {spots[jackSpot(env.game)].id}")

    while not all(env.terminations.values()):
        agent = env.agent_selection
        action = players[agent].act(env, rng)
        if agent == Side.jack:
            night, left = tf.getNight() + 1, tf.movesLeft()
            print(f"night {night}, {left:>2} moves left: Jack {describe(env, action)}")
        env.step(action)
        if not args.no_render:
            wait(env, args.delay)

    info = env.infos[Side.jack]
    print(f"result: {info['outcome'].name}, {info['winner'].value} wins")
    if not args.no_render:
        wait(env, args.hold)
    env.close()


if __name__ == "__main__":
    main()
