"""The PettingZoo env (doc/rl-review.md S6, R2, R5, B2, B3, B8)."""

import numpy as np
import pytest
from pettingzoo.test import api_test

from packages.env.tests.rl.rule_policy import RulePolicy
from whitechapel.core.policy_registry import POLICIES
from whitechapel.core.testing.present import present
from whitechapel.env.commands.jack_commands import JackMove
from whitechapel.env.commands.police_commands import MovePolice, PoliceArrest, PoliceSearch
from whitechapel.env.components.graph.board_loader import loadBoard
from whitechapel.env.components.track.move_kind import MoveKind
from whitechapel.env.rl.actions.jack_actions import JACK_MOVE_KINDS
from whitechapel.env.rl.env import WhitechapelEnv
from whitechapel.env.rl.episode import Episode
from whitechapel.env.rl.observations.jack_observation import JACK_SPOT_FEATURES
from whitechapel.env.rl.outcome import Outcome
from whitechapel.env.rl.police_action_kind import PoliceActionKind
from whitechapel.env.rl.reward_config import RewardConfig
from whitechapel.env.rl.side import Side
from whitechapel.env.rl.whole_game import playWholeGame
from whitechapel.env.testing.actors import activeActor


@pytest.fixture(scope="module")
def env():
    return WhitechapelEnv()


def play(env, seed, jack=None, police=None):
    """Play one episode; a side's policy is random unless given as a rule (env, legal) -> action.
    The game's (actions, total rewards, outcome and winner)."""
    jackPolicy = RulePolicy(Side.jack, jack) if jack else POLICIES.make(Side.jack, "random")
    policePolicy = RulePolicy(Side.police, police) if police else POLICIES.make(Side.police, "random")
    return playWholeGame(env, jackPolicy, policePolicy, seed)


@pytest.mark.filterwarnings("ignore::UserWarning")  # style tips: dict obs, agent names
def test_pettingzoo_api(env):
    api_test(env, num_cycles=200)


def test_only_the_side_to_move_gets_legal_actions(env):  # B3
    env.reset(seed=0)
    for _ in range(60):
        agent = env.agent_selection
        other = Side.police if agent == Side.jack else Side.jack
        assert env.observe(agent)["action_mask"].sum() > 0
        assert env.observe(other)["action_mask"].sum() == 0
        env.step(int(np.flatnonzero(env.observe(agent)["action_mask"])[0]))


def test_illegal_action_raises(env):
    env.reset(seed=0)
    mask = env.observe(env.agent_selection)["action_mask"]
    with pytest.raises(ValueError):
        env.step(int(np.flatnonzero(mask == 0)[0]))


def test_jack_sees_no_beliefs_police_critic_gets_the_truth(env):  # B8, R5
    env.reset(seed=0)
    jack = env.observe(Side.jack)["observation"]
    police = env.observe(Side.police)["observation"]
    assert set(jack) == {"spots", "crossings", "globals"}
    assert set(police) == {"spots", "crossings", "globals", "privileged"}
    trackingFacade = env.game.trackingFacade
    assert police["privileged"]["jack_location"][trackingFacade.jackLocation().idx] == 1
    assert police["privileged"]["hideout"][trackingFacade.hideout().idx] == 1
    assert jack["spots"][trackingFacade.jackLocation().idx, 0] == 1  # jack_here


@pytest.mark.parametrize("seed", range(8))
def test_random_games_end_zero_sum(env, seed):  # B2
    game = play(env, seed)
    assert game.outcome in {Outcome.JACK_ESCAPED, Outcome.JACK_ARRESTED, Outcome.JACK_OUT_OF_MOVES}
    assert game.winner == (Side.jack if game.outcome == Outcome.JACK_ESCAPED else Side.police)
    assert all(env.terminations.values())  # both agents terminated


def test_outcome_reward_is_zero_sum():
    off = {"nightOutcome": 0, "jackDistance": 0, "policeDistance": 0, "policeRoute": 0, "policeLocation": 0}
    env = WhitechapelEnv(rewardConfig=RewardConfig(**off, policeHideout=0))
    game = play(env, 3)
    assert game.rewards[Side.jack] == -game.rewards[Side.police] and abs(game.rewards[Side.jack]) == 1
    assert (game.rewards[Side.jack] > 0) == (game.winner == Side.jack)


def test_same_seed_same_game(env):
    assert play(env, 42).actions == play(env, 42).actions


def test_a_games_shaping_adds_up_to_zero():  # R5: shaping only moves reward earlier, never adds any
    env = WhitechapelEnv(rewardConfig=RewardConfig(nightOutcome=0, policeLocation=0, policeHideout=0))
    game = play(env, 5)
    assert abs(game.rewards[Side.jack]) == pytest.approx(1.0, abs=1e-9)  # the outcome alone
    assert game.rewards[Side.police] == pytest.approx(-game.rewards[Side.jack], abs=1e-9)


def headHome(env, legal):
    enc, trackingFacade = env.encoding, env.game.trackingFacade
    if enc.jack.declare in legal:
        return enc.jack.declare
    goal = trackingFacade.hideout().idx
    d = loadBoard().spotDistances
    return int(min(legal, key=lambda a: d[enc.jack.moveSpot(a), goal] if enc.jack.isMove(a) else 99))


def standStillAndSearch(env, legal):
    enc = env.encoding
    trackingFacade = env.game.trackingFacade

    stay = enc.police.move(trackingFacade.policeLocation(activeActor(trackingFacade)).idx)
    if stay in legal:
        return stay  # stay put (moving phase)
    searches = [a for a in legal if enc.police.kind(a) == PoliceActionKind.search]
    return int(searches[0])


def arrestJackIfAdjacent(env, legal):  # cheats with the truth: only to force an arrest
    enc = env.encoding
    arrest = enc.police.arrest(env.game.trackingFacade.jackLocation().idx)
    return arrest if arrest in legal else int(legal[0])


def test_game_ends_right_at_the_arrest(env):
    for seed in range(30):
        game = play(env, seed, police=arrestJackIfAdjacent)
        if game.outcome == Outcome.JACK_ARRESTED:
            assert game.actions[-1][0] == Side.police  # the arrest was the last action
            return
    pytest.fail("no arrest in 30 games")


def test_out_of_moves_ends_the_game(env):
    def avoidHome(env, legal):
        enc = env.encoding
        if enc.jack.skip in legal:
            return enc.jack.skip
        goal = env.game.trackingFacade.hideout().idx
        safe = [a for a in legal if enc.jack.moveSpot(a) != goal]
        return int((safe or list(legal))[0])

    game = play(env, 2, jack=avoidHome, police=standStillAndSearch)
    assert game.outcome == Outcome.JACK_OUT_OF_MOVES
    assert game.actions[-1][0] == Side.jack  # ended right after Jack's last move


def test_jack_escapes_all_nights(env):
    for seed in range(10):
        if play(env, seed, jack=headHome, police=standStillAndSearch).outcome == Outcome.JACK_ESCAPED:
            assert env.game.trackingFacade.night() == 3
            return
    pytest.fail("greedy Jack never escaped in 10 games")


def test_single_night_mode_ends_after_night_one():
    env = WhitechapelEnv(Episode.night)
    for seed in range(10):
        game = play(env, seed, jack=headHome, police=standStillAndSearch)
        if game.outcome == Outcome.JACK_ESCAPED_NIGHT:
            assert env.game.trackingFacade.night() == 1
            assert game.winner == Side.jack
            return
    pytest.fail("no night escape in 10 games")


def test_without_police_belief_the_game_is_the_same():
    # belief=None only skips the belief tracker; the game itself must not change
    withBelief = play(WhitechapelEnv(rewardConfig=RewardConfig().withoutBelief()), 8)
    without = play(WhitechapelEnv(belief=None), 8)
    assert (withBelief.actions, withBelief.outcome) == (without.actions, without.outcome)


def test_without_police_belief_nothing_may_read_it():
    env = WhitechapelEnv(belief=None)
    env.reset(seed=1)
    with pytest.raises(RuntimeError, match="doesn't track the police belief"):
        env.encoding.observe(Side.police, env.game)
    with pytest.raises(ValueError, match="reads the police belief"):
        WhitechapelEnv(belief=None, rewardConfig=RewardConfig())


def test_jack_sees_the_distance_to_his_hideout():
    env = WhitechapelEnv()
    env.reset(seed=2)
    col = JACK_SPOT_FEATURES.index("hideout_distance")
    d = env.observe(Side.jack)["observation"]["spots"][:, col]
    trackingFacade = env.game.trackingFacade
    home, here = present(trackingFacade.hideout()).idx, present(trackingFacade.jackLocation()).idx
    assert d[home] == 0 and 0 < d[here] <= 1 and d.min() >= 0 and d.max() <= 1
    # a neighbour of the hideout is one step away: the smallest non-zero distance
    assert np.isclose(d[d > 0].min(), d[np.argsort(d)[1]])


def test_action_decoders_invert_the_encoders(env):
    enc = env.encoding
    for kind in JACK_MOVE_KINDS:
        for spot in (0, 17, enc.board.spotCount - 1):
            a = enc.jack.move(kind, spot)
            assert enc.jack.isMove(a) and (enc.jack.moveKind(a), enc.jack.moveSpot(a)) == (kind, spot)
    assert (
        not enc.jack.isMove(enc.jack.declare)
        and not enc.jack.isMove(enc.jack.skip)
        and enc.jack.size - 1 == enc.jack.skip
    )
    for encode, kind, target in (
        (enc.police.move, PoliceActionKind.move, enc.board.crossingCount - 1),
        (enc.police.search, PoliceActionKind.search, 0),
        (enc.police.arrest, PoliceActionKind.arrest, enc.board.spotCount - 1),
    ):
        a = encode(target)
        assert (enc.police.kind(a), enc.police.target(a)) == (kind, target)
    assert enc.police.arrest(enc.board.spotCount - 1) == enc.police.size - 1


def test_the_action_layout_is_the_one_the_trained_networks_learnt(env):
    # indices fixed by the trained weights: Jack's kinds in blocks of S, the police's moves first
    enc = env.encoding
    assert (enc.board.spotCount, enc.board.crossingCount) == (195, 234)
    assert [enc.jack.move(k, 5) for k in (MoveKind.normal, MoveKind.alley, MoveKind.coach)] == [5, 200, 395]
    assert (enc.jack.declare, enc.jack.skip) == (585, 586)
    assert (enc.police.move(7), enc.police.search(7), enc.police.arrest(7)) == (7, 241, 436)


def test_every_legal_command_encodes_to_the_action_that_decodes_to_it():
    env = WhitechapelEnv()
    enc = env.encoding
    env.reset(seed=3)
    for _ in range(300):
        if all(env.terminations.values()):
            break
        trackingFacade = env.game.trackingFacade
        commands = present(env.game.fsm.currentState).getAvailableCommands(activeActor(trackingFacade))
        for action, command in enc.legalActions(env.agent_selection, commands).items():
            if env.agent_selection == Side.jack and enc.jack.isMove(action):
                assert isinstance(command, JackMove) and enc.jack.moveSpot(action) == command.to.idx
            elif env.agent_selection == Side.police:
                assert isinstance(command, MovePolice | PoliceSearch | PoliceArrest)
                assert (enc.police.kind(action) == PoliceActionKind.move) == isinstance(command, MovePolice)
                where = command.to if isinstance(command, MovePolice) else command.at
                assert enc.police.target(action) == where.idx
        env.step(env.legalActions()[0])


def test_the_env_draws_nothing():
    with pytest.raises(ValueError, match="draws nothing"):
        WhitechapelEnv(render_mode="human")  # a game is watched with make play
    env = WhitechapelEnv(Episode.night)
    env.reset(seed=1)
    assert env.render_mode is None and env.render() is None
    env.close()


def test_resets_without_a_seed_draw_games_from_the_last_seeded_reset():
    # a training run seeds its envs once: every later game still replays the same
    def goals(env: WhitechapelEnv) -> list:
        env.reset(seed=3)
        seen = [env.game.trackingFacade.hideout()]
        for _ in range(3):
            env.reset()
            seen.append(env.game.trackingFacade.hideout())
        return seen

    first = goals(WhitechapelEnv(belief=None))
    assert goals(WhitechapelEnv(belief=None)) == first
    assert len(set(first[1:])) > 1  # each reset a new game
