"""Auxiliary heads (agents/networks/gnn/auxiliary_graph_actor.py, doc/auxiliary-heads.md),
on the toy game: the chaser may learn where home is (its truth, which only its
critic reads), the runner has nothing to learn."""

import math

import numpy as np
import pytest
import torch

from whitechapel.agents.networks import AuxiliaryLearner, NetworkSpec, batch
from whitechapel.agents.networks.gnn import AuxiliaryGraphActor
from whitechapel.agents.networks.gnn.graph_shape import GraphShape
from whitechapel.core.auxiliary_target import AuxiliaryTarget
from whitechapel.core.graph_head import GraphHead
from whitechapel.core.graph_spec import GraphSpec
from whitechapel.core.observation_keys import OBSERVATION, PRIVILEGED
from whitechapel.toy.cell_feature import CellFeature
from whitechapel.toy.toy_board import LINKS, NODES
from whitechapel.toy.toy_env import ToyEnv
from whitechapel.toy.toy_graph import graphSpec
from whitechapel.toy.toy_side import ToySide
from whitechapel.toy.turns import observeTurn

HIDDEN = 16


def gnn(*, auxiliary: bool = False) -> NetworkSpec:
    return NetworkSpec.of("gnn", hidden=HIDDEN, layers=1, auxiliary=auxiliary)


@pytest.fixture(scope="module")
def env():
    return ToyEnv(trail=True)  # the chaser observes the trail


def actorOf(env: ToyEnv, side: ToySide, network: NetworkSpec):
    actor, _ = network.build(env.observation_space(side), int(env.action_space(side).n), graphSpec(side))
    return actor


def headed(env: ToyEnv) -> AuxiliaryGraphActor:
    """A new chaser actor with auxiliary heads."""
    actor = actorOf(env, ToySide.chaser, gnn(auxiliary=True))
    if not isinstance(actor, AuxiliaryGraphActor):
        raise TypeError(f"a chaser with heads is an AuxiliaryGraphActor, not a {type(actor).__name__}")
    return actor


def withHome(obs: dict, home: int) -> dict:
    """The chaser's observation with home on another cell: the truth only."""
    truth = np.zeros(NODES, np.float32)
    truth[home] = 1
    return {**obs, OBSERVATION: {**obs[OBSERVATION], PRIVILEGED: {"home": truth}}}


def stacked(*observations):
    """The observations as one batch, part by part."""
    first = observations[0]
    if isinstance(first, dict):
        return {key: stacked(*(observation[key] for observation in observations)) for key in first}
    return np.stack(observations)


def test_an_actor_with_heads_gets_one_per_target_its_side_declares(env):
    chaser = actorOf(env, ToySide.chaser, gnn(auxiliary=True))
    assert isinstance(chaser, AuxiliaryLearner)
    assert {key.split(".")[1] for key in chaser.state_dict() if key.startswith("auxiliaryHeads.")} == {"home"}
    # the runner declares no target, so it has no heads; nor has an actor whose shape doesn't ask
    runner = actorOf(env, ToySide.runner, gnn(auxiliary=True))
    plain = actorOf(env, ToySide.chaser, gnn())
    assert not isinstance(runner, AuxiliaryLearner) and not isinstance(plain, AuxiliaryLearner)


def test_the_heads_change_nothing_the_actor_plays(env):
    obs = batch(observeTurn(env, ToySide.chaser))
    torch.manual_seed(0)
    plain = actorOf(env, ToySide.chaser, gnn())
    torch.manual_seed(0)
    withHeads = headed(env)
    assert torch.equal(plain(obs)[0], withHeads(obs)[0])  # the same weights play the same moves
    assert torch.equal(withHeads.auxiliaryLoss(obs).logits, withHeads(obs)[0])


def test_the_loss_is_the_mean_minus_log_p_of_the_truth_where_it_is_known(env):
    actor = headed(env)
    obs = observeTurn(env, ToySide.chaser)
    one, other = (actor.auxiliaryLoss(batch(withHome(obs, home))) for home in (2, 6))
    both = actor.auxiliaryLoss(stacked(withHome(obs, 2), withHome(obs, 6)))
    assert both.parts["home"] == pytest.approx((one.parts["home"] + other.parts["home"]) / 2, rel=1e-5)
    assert both.total.item() == pytest.approx(both.parts["home"], rel=1e-5) and both.total.requires_grad
    assert both.oneOfN["home"] == pytest.approx(math.exp(both.parts["home"]))
    assert NODES / 2 < both.oneOfN["home"] < 2 * NODES  # a new head guesses about evenly
    unknown = withHome(obs, 0)
    unknown[OBSERVATION][PRIVILEGED]["home"][:] = 0  # a truth the env doesn't know: left out
    assert actor.auxiliaryLoss(batch(unknown)).parts == {}


def test_a_prior_starts_the_head_from_its_distribution(env):
    # a target whose prior is the chaser's own piece: where the prior is 0, the truth is unlikely
    graph = GraphSpec(
        graphSpec(ToySide.chaser).nodeTypes,
        (np.array(LINKS, dtype=np.int64).T,),
        (GraphHead("cell", 1),),
        privileged=("home",),
        auxiliary=(AuxiliaryTarget("home", "home", "cell", prior=CellFeature.own),),
    )
    actor = AuxiliaryGraphActor(
        env.observation_space(ToySide.chaser), graph, NODES, GraphShape(layers=1, hidden=HIDDEN, auxiliary=True)
    )
    obs = observeTurn(env, ToySide.chaser)
    own = int(np.argmax(obs[OBSERVATION]["cells"][:, CellFeature.own]))
    elsewhere = next(cell for cell in range(NODES) if cell != own)
    assert actor.auxiliaryLoss(batch(withHome(obs, own))).parts["home"] < 1
    assert actor.auxiliaryLoss(batch(withHome(obs, elsewhere))).parts["home"] > 10  # about -log 1e-6
    with pytest.raises(ValueError, match="column 9"):
        unknownColumn = AuxiliaryTarget("home", "home", "cell", prior=9)
        AuxiliaryGraphActor(
            env.observation_space(ToySide.chaser),
            GraphSpec(graph.nodeTypes, graph.relations, graph.heads, privileged=("home",), auxiliary=(unknownColumn,)),
            NODES,
            GraphShape(layers=1, hidden=HIDDEN, auxiliary=True),
        )


def test_only_a_graph_network_has_heads():
    assert NetworkSpec.of("gnn").withAuxiliary(auxiliary=True) == NetworkSpec.of("gnn", auxiliary=True)
    assert NetworkSpec.of("mlp").withAuxiliary(auxiliary=False) == NetworkSpec.of("mlp")
    with pytest.raises(ValueError, match="no auxiliary heads"):
        NetworkSpec.of("mlp").withAuxiliary(auxiliary=True)
