"""Letters from Whitechapel as the trainer sees it (env/rl/whitechapel_game.py)."""

import argparse
import pickle

import pytest

from packages.env.tests.rl.whitechapel import GAME
from thoth.core.config_options import addOptions, optionFields, optionsOf
from thoth.core.episode_end import EpisodeEnd
from thoth.core.game_registry import GAMES
from thoth.core.metrics import WIN
from thoth.core.observation_keys import EPISODE_END
from thoth.core.policy_registry import POLICIES
from thoth.core.represented_side import RepresentedSide
from thoth.core.testing.bounded import steps
from thoth.core.warm_up import WarmUp
from whitechapel.env.components.track.move_kind import MoveKind
from whitechapel.env.fsm.game_end import GameEnd
from whitechapel.env.rl.env import WhitechapelEnv
from whitechapel.env.rl.outcome import Outcome
from whitechapel.env.rl.reads import BELIEF
from whitechapel.env.rl.reward_config import RewardConfig
from whitechapel.env.rl.side import Side
from whitechapel.env.rl.whitechapel_game import ARREST, WhitechapelGame
from whitechapel.env.testing.whole_game import playWholeGame


def test_the_sides_episodes_and_metrics_jack_first_and_the_whole_game_last():
    assert GAME.sides == (Side.jack, Side.police) and GAME.side("police") is Side.police
    assert GAME.episodes == ("night", "game") and GAME.metrics == (WIN, ARREST)
    with pytest.raises(ValueError):
        GAME.side("detective")
    assert pickle.loads(pickle.dumps(GAME)).sides == GAME.sides  # it goes to worker processes


def test_each_sides_warm_up_records_as_many_decisions_as_its_games_need():
    assert GAME.warmUp(Side.jack) == WarmUp(decisions=40_000)
    assert GAME.warmUp(Side.police) == WarmUp(decisions=60_000, keep=0.25)  # ~290 decisions a game, much alike


def test_only_the_police_observe_the_belief_and_the_env_runs_it_only_when_read():
    assert RepresentedSide(Side.police).reads == {BELIEF} and not RepresentedSide(Side.jack).reads
    assert GAME.env("game", frozenset({BELIEF})).belief is not None
    plain = GAME.env("night", frozenset())
    assert plain.belief is None and plain.rewardConfig == RewardConfig()  # the shaping's belief terms are then 0


def test_an_episode_ends_with_its_winner_and_whether_jack_was_arrested():
    seen = {}
    for seed in steps(40):  # random police against a Jack heading straight home: both endings come up soon
        env = WhitechapelEnv()
        jack, police = POLICIES.make(Side.jack, "shortest_path"), POLICIES.make(Side.police, "random")
        playWholeGame(env, jack, police, seed)
        info = env.infos[Side.jack]
        seen[info["outcome"]] = info[EPISODE_END]
        if {Outcome.JACK_ARRESTED, Outcome.JACK_ESCAPED} <= set(seen):
            break
    assert seen[Outcome.JACK_ARRESTED] == EpisodeEnd(Side.police, frozenset({ARREST}))
    assert seen[Outcome.JACK_ESCAPED] == EpisodeEnd(Side.jack)


@pytest.mark.parametrize(
    ("end", "outcome", "winner", "hits"),
    [
        (GameEnd.jackEscaped, Outcome.JACK_ESCAPED, Side.jack, frozenset()),
        (GameEnd.jackArrested, Outcome.JACK_ARRESTED, Side.police, frozenset({ARREST})),
        (GameEnd.jackStuck, Outcome.JACK_OUT_OF_MOVES, Side.police, frozenset()),
    ],
)
def test_each_ending_has_one_outcome_and_one_winner(end, outcome, winner, hits):
    # the one table from the game's end to the reward: the winner gets +outcome, the loser -outcome
    env = WhitechapelEnv()
    env.reset(seed=0)
    env.game.fsm.switchToState(env.game.fsm.gameEnd(end))
    assert env.ended() == (EpisodeEnd(winner, hits), {"outcome": outcome})
    assert Outcome.of(end) is outcome and outcome.jackWon == end.jackWon


def test_a_single_night_jack_got_home_from_is_his_win():
    assert Outcome.of(None) is Outcome.JACK_ESCAPED_NIGHT and Outcome.JACK_ESCAPED_NIGHT.jackWon


def test_a_sides_reward_keys_set_its_own_fields_and_the_games_keys_pass_through():
    assert GAME.rewardsFor(Side.police, {}) == GAME.defaultRewards() == RewardConfig()
    police = GAME.rewardsFor(Side.police, {"shaper": "formation", "gamma": 0.99, "nightOutcome": 0.3})
    assert police == RewardConfig(policeShaper="formation", gammaPolice=0.99, nightOutcome=0.3)
    assert GAME.rewardsFor(Side.jack, {"shaper": "none", "gamma": 0.9}) == RewardConfig(
        jackShaper="none", gammaJack=0.9
    )


def test_the_reward_keys_are_options_of_the_whole_game_and_of_each_side():
    options = GAME.rewardOptions()
    assert [f.name for f in optionFields(options.shared)] == ["outcome", "nightOutcome"]
    assert [f.name for f in optionFields(options.side)] == ["shaper", "gamma"]
    parser = argparse.ArgumentParser()
    addOptions(parser, options.side, prefix="police-rewards", side="police")
    given = optionsOf(
        options.side, parser.parse_args(["--police-rewards-shaper", "formation"]), prefix="police-rewards"
    )
    assert given == {"shaper": "formation", "gamma": None}  # None: left out, the side's default


def test_a_reward_key_the_side_has_not_got_or_a_shaper_it_has_none_of_is_refused():
    with pytest.raises(ValueError, match="police's rewards have no weight: their keys are gamma, nightOutcome"):
        GAME.rewardsFor(Side.police, {"weight": 1.0})
    with pytest.raises(ValueError, match="no police shaper 'home'"):
        GAME.rewardsFor(Side.police, {"shaper": "home"})


def test_the_config_files_name_loads_the_game():
    assert isinstance(GAMES.load("whitechapel"), WhitechapelGame)


def test_an_actions_kind_in_the_games_words():
    env = GAME.env("game", frozenset())
    police, jack = env.encoding.police, env.encoding.jack
    kinds = [GAME.actionKind(env, Side.police, a) for a in (0, police.crossings, police.crossings + police.spots)]
    assert kinds == ["move", "search", "arrest"]
    jackKinds = [GAME.actionKind(env, Side.jack, a) for a in (jack.move(MoveKind.alley, 3), jack.declare, jack.skip)]
    assert jackKinds == ["alley", "declare", "silent"]
