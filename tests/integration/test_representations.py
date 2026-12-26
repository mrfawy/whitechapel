"""Every representation each game registers (core/representation_registry.py)
plays its game from the side's view alone: its observations fit its spaces,
its choices are legal actions, and its critic's parts fit the critic's space.
Each game's own episode, the first of its episodes, a seat playing through the
representation and the other at random."""

import random

import pytest

from thoth.core.game_registry import GAMES
from thoth.core.representation_names import RepresentationNames
from thoth.core.representation_registry import ACTOR_REPRESENTATIONS, CRITIC_REPRESENTATIONS
from thoth.core.represented_side import RepresentedSide
from thoth.core.testing.bounded import steps

MOST_STEPS = 5000  # a night of Whitechapel at random is the longest episode

REPRESENTED = [
    (name, side, actor, critic)
    for name in GAMES.registeredKeys()
    for side in GAMES.load(name).sides
    for actor in ACTOR_REPRESENTATIONS.names(side)
    for critic in CRITIC_REPRESENTATIONS.names(side)
]


def test_every_game_registers_its_own_representations_for_each_side():
    assert {name for name, *_ in REPRESENTED} == set(GAMES.registeredKeys())
    assert all(
        RepresentationNames().actor in ACTOR_REPRESENTATIONS.names(side)
        and RepresentationNames().critic in CRITIC_REPRESENTATIONS.names(side)
        for name in GAMES.registeredKeys()
        for side in GAMES.load(name).sides
    )


@pytest.mark.parametrize(("name", "side", "actor", "critic"), REPRESENTED)
def test_a_representation_plays_its_game_from_its_view_with_legal_choices(name, side, actor, critic):
    game = GAMES.load(name)
    represented = RepresentedSide(side, RepresentationNames(actor, critic))
    env = game.env(game.episodes[0], represented.reads)
    env.reset(seed=1)
    rng, decisions = random.Random(1), 0
    for _ in steps(MOST_STEPS):
        if all(env.terminations.values()):
            break
        if env.agent_selection != side:
            env.step(rng.choice(env.legalActions()))
            continue
        observed = represented.trainingObserved(env, side)
        assert represented.trainingSpace.contains(observed.observation)
        assert observed.choices and set(observed.choices.values()) <= set(env.legalActions())
        env.step(observed.gameAction(rng.choice(sorted(observed.choices))))
        decisions += 1
    assert decisions > 0
