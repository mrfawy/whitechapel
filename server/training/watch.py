"""Watch one game on the pygame board: scripted bots or trained checkpoints.

    make watch                                              # shortest_path Jack vs random police
    make watch JACK=training/checkpoints/<run>/best.pt NIGHT=1 SEED=3
    uv run --group train --group ui python -m training.watch --help

Each side is a bot name from rl/bots.py or a checkpoint path (.pt). The board
shows Jack, the officers, the police's location belief (red) and hideout belief
(green). The console prints one line per Jack decision and the outcome.
"""

import argparse
import random
import time
from pathlib import Path

from rl.bots import BOTS, Bot, bot
from rl.common import Side
from rl.env import WhitechapelEnv


REPO = Path(__file__).resolve().parents[2]


def checkpointPath(spec: str) -> Path:
    """A checkpoint path as given, or relative to server/ or the repo root."""
    for p in (Path(spec), REPO / "server" / spec, REPO / spec):
        if p.is_file():
            return p
    raise SystemExit(f"no checkpoint at {spec}")


def player(side: Side, spec: str, greedy: bool) -> Bot:
    if spec.endswith(".pt"):
        spec = str(checkpointPath(spec))
        from rl.policies import loadActor, trainedPolicy  # torch only when needed

        _, trainedSide, meta = loadActor(Path(spec))
        if trainedSide != side:
            raise SystemExit(f"{spec} was trained for {trainedSide.value}, not {side.value}")
        print(f"{side.value}: {spec} (run {meta.get('run')}, win rate {meta.get('win_rate', 0):.0%})")
        return trainedPolicy(Path(spec), greedy=greedy)
    if spec not in BOTS[side]:
        raise SystemExit(f"{spec!r} is neither a checkpoint nor a {side.value} bot {sorted(BOTS[side])}")
    print(f"{side.value}: bot {spec}")
    return bot(side, spec)


def describe(env: WhitechapelEnv, action: int) -> str:
    enc, tf = env.encoding, env.game.trackingFacade
    if action == enc.DECLARE:
        return "declares his escape"
    if action == enc.SKIP:
        return "stays silent on his hideout"
    kind = ["normal", "alley", "coach"][action // enc.S]
    to = env.game.graphFacade.gJack.idx_id[action % enc.S]
    return f"{kind} move to {to}"


def wait(env: WhitechapelEnv, seconds: float):
    """Pause, redrawing so the window stays responsive."""
    end = time.time() + seconds
    while time.time() < end:
        env.render()
        time.sleep(0.03)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--jack", default="shortest_path", help="bot name or checkpoint .pt")
    p.add_argument("--police", default="random", help="bot name or checkpoint .pt")
    p.add_argument("--seed", type=int, default=None, help="game seed (default: random)")
    p.add_argument("--single-night", action="store_true", help="stop after night 1 (as in stage 0)")
    p.add_argument("--delay", type=float, default=0.6,
                   help="seconds to pause after every action (Jack's and each officer's)")
    p.add_argument("--hold", type=float, default=5.0, help="seconds to keep the final board on screen")
    p.add_argument("--greedy", action="store_true", help="trained policies take their most likely action")
    p.add_argument("--no-render", action="store_true", help="console only, no window")
    args = p.parse_args()

    seed = args.seed if args.seed is not None else random.randrange(10_000)
    players = {
        Side.jack: player(Side.jack, args.jack, args.greedy),
        Side.police: player(Side.police, args.police, args.greedy),
    }
    env = WhitechapelEnv(single_night=args.single_night, render_mode=None if args.no_render else "human")
    env.reset(seed=seed)
    rng = random.Random(seed)
    tf = env.game.trackingFacade
    print(f"seed {seed}: hideout {tf.getJackGoal().id}, crime scene {tf.getJackLoc().id}")

    while not all(env.terminations.values()):
        agent = env.agent_selection
        action = players[agent](env, agent, rng)
        if agent == Side.jack:
            night, left = tf.getNight() + 1, tf.moveTracker.getMovesLeft()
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
