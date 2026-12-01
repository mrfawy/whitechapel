"""Evaluation matches: whole games between a Jack and a police policy, on fixed seeds."""

from rl.env import WhitechapelEnv
from rl.outcome import Outcome
from rl.policies import Policy
from rl.side import Side
from rl.whole_game import playWholeGame
from training.league.match_result import MatchResult


def matchSeed(jackId: int, policeId: int) -> int:
    """The first game's seed of a match between two league players: the same
    pairing always gets the same games. Note: pairs collide once a police id
    passes 1000 (~250 generations); changing the formula would change which
    games new pairs play, so it stays."""
    return 100_000 + 1_000 * jackId + policeId


def probeSeed(generation: int, opponentId: int) -> int:
    """The first game's seed of a main exploiter's probe or check against a
    league player: the same generation and opponent get the same games, apart
    from the table's matches."""
    return 50_000_000 + 10_000 * generation + opponentId


def play(jack: Policy, police: Policy, games: int, seed: int) -> MatchResult:
    """`games` whole games, seeds seed, seed+1, …; the same seeds give the same setups."""
    if jack.side != Side.jack or police.side != Side.police:
        raise ValueError(f"a match is a Jack against the police, not {jack} against {police}")
    env = WhitechapelEnv(policeBelief=police.readsBelief)
    wins = arrests = 0
    for g in range(games):
        game = playWholeGame(env, jack, police, seed + g)
        wins += game.outcome.jackWon
        arrests += game.outcome == Outcome.JACK_ARRESTED
    return MatchResult(games, wins, arrests)
