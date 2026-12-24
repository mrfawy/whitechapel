"""A traced game played again: its environment reset with the game's seed and
stepped with its recorded moves, so every position comes back exactly as it
was played (doc/telemetry.md, "The requirement replay rests on"). It checks
on the way that it is the same game: the trace is of this game at its version
(`Game.version`), each move is the recorded side's and legal (the env refuses
an illegal one), and the game ends where the trace does, won by its winner."""

from collections.abc import Iterator
from typing import TypeVar

from pettingzoo import AECEnv

from whitechapel.core.game import Game
from whitechapel.core.observation_keys import EPISODE_END
from whitechapel.core.reward_settings import RewardSettings
from whitechapel.core.turn_based_env import TurnBasedEnv
from whitechapel.telemetry.game_row import GameRow
from whitechapel.telemetry.trace import Trace

EnvT = TypeVar("EnvT", bound=AECEnv)


def replay(
    game: Game,
    trace: Trace,
    gameRow: GameRow,
    *,
    rewards: RewardSettings | None = None,
    reads: frozenset[str] = frozenset(),
) -> Iterator[TurnBasedEnv]:
    """The game's environment at each of the traced game's decisions, in order,
    before the decision's move: one env, stepped on between them. It runs
    every optional part a side's observation reads, so any network can be
    asked about a position, and `reads` too (what the bots to be asked read,
    `Policy.reads`); `rewards` are the settings it was played with (None: the
    game's defaults), which only its rewards depend on. ValueError for a
    trace of another game or another version of it."""
    checkVersion(game, trace)
    observed = frozenset[str]().union(*(game.observationReads(side) for side in game.sides), reads)
    yield from replayIn(game.env(gameRow.episode, observed, rewards), trace, gameRow)


def checkVersion(game: Game, trace: Trace) -> None:
    """ValueError unless the trace is of `game` at its version: the one a
    replay plays as it was played."""
    if trace.game != game.name:
        raise ValueError(f"trace {trace.name} is of {trace.game}, not {game.name}")
    if trace.gameVersion != game.version:
        raise ValueError(
            f"trace {trace.name} is of {trace.game} version {trace.gameVersion}, which no longer plays the same: "
            f"{game.name} is at version {game.version}"
        )


def replayIn(env: EnvT, trace: Trace, gameRow: GameRow) -> Iterator[EnvT]:
    """`replay` in an env of the caller's (the game's, or one wrapped around it),
    without the version check; ValueError when the game doesn't play the same in it."""
    env.reset(seed=gameRow.seed)
    decisions = trace.decisionsOf(gameRow)
    for row in decisions:
        if all(env.terminations.values()) or env.agent_selection.value != row.side:
            raise ValueError(f"game {gameRow.game} of {trace.name} doesn't replay: step {row.step} was {row.side}'s")
        yield env
        env.step(row.action)
    if not all(env.terminations.values()):
        raise ValueError(f"game {gameRow.game} of {trace.name} doesn't replay: it goes on after {len(decisions)} steps")
    winner = env.infos[env.possible_agents[0]][EPISODE_END].winner.value
    if winner != gameRow.winner:
        raise ValueError(f"game {gameRow.game} of {trace.name} doesn't replay: {winner} won, not {gameRow.winner}")
