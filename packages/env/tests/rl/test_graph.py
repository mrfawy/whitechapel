"""Whitechapel's observations as graphs (env/rl/graph.py, doc/rl-review.md R3): the
nodes, the kinds of link and the actions scored where they point."""

import numpy as np
from gymnasium import spaces

from whitechapel.core.observation_keys import OBSERVATION, PRIVILEGED
from whitechapel.env.components.graph.graph_facade import GraphFacade
from whitechapel.env.rl.actions.jack_actions import JACK_MOVE_KINDS
from whitechapel.env.rl.env import WhitechapelEnv
from whitechapel.env.rl.graph import graphSpec, links
from whitechapel.env.rl.observations.police_observation import POLICE_SPOT_FEATURES, PRIVILEGED_FIELDS
from whitechapel.env.rl.side import Side


def test_every_spot_and_crossing_is_a_node_and_every_action_is_scored():
    graphFacade = GraphFacade()
    spots, crossings = len(graphFacade.spots()), len(graphFacade.crossings())
    assert (spots, crossings) == (195, 234)
    env = WhitechapelEnv(belief=None)
    counts = {"spot": spots, "crossing": crossings}
    for side in Side:
        graph = graphSpec(side)
        assert [(t.name, t.key) for t in graph.nodeTypes] == [("spot", "spots"), ("crossing", "crossings")]
        scored = sum(counts[head.nodeType] * head.actions for head in graph.heads) + graph.globalActions
        assert scored == env.action_space(side).n
    assert [(h.nodeType, h.actions) for h in graphSpec(Side.jack).heads] == [("spot", len(JACK_MOVE_KINDS))]
    assert graphSpec(Side.jack).globalActions == 2  # declare, stay silent
    assert [(h.nodeType, h.actions) for h in graphSpec(Side.police).heads] == [("crossing", 1), ("spot", 2)]
    assert graphSpec(Side.police).privileged == tuple(PRIVILEGED_FIELDS)  # the critic's truth, never reordered


def test_a_sides_graph_is_the_same_object_every_time():
    # the networks cache what they build from it, by identity
    assert graphSpec(Side.jack) is graphSpec(Side.jack) and graphSpec(Side.police) is not graphSpec(Side.jack)


def test_messages_travel_the_map_jacks_moves_and_the_police_moves():
    spots = len(GraphFacade().spots())
    board, jack, police = links()
    for kind in (board, jack, police):
        assert kind.shape[0] == 2 and kind.shape[1] > 0 and not np.any(kind[0] == kind[1])  # no self-links
    assert np.all(jack < spots)  # jack: spots only
    assert np.all(police >= spots)  # police: crossings only
    assert np.any((board[0] < spots) != (board[1] < spots))  # the map links spots to crossings ...
    assert np.any((board[0] >= spots) & (board[1] >= spots))  # ... and crossings to crossings


def test_the_police_may_learn_where_jack_is_on_top_of_their_belief_and_jack_has_nothing_to_learn():
    (target,) = graphSpec(Side.police).auxiliary
    assert (target.name, target.truth, target.nodeType) == ("jack_spot", "jack_location", "spot")  # in trained weights
    assert target.truth in PRIVILEGED_FIELDS and target.prior is not None
    assert POLICE_SPOT_FEATURES[target.prior] == "location_belief"
    spots = len(GraphFacade().spots())
    observation = WhitechapelEnv(belief=None).observation_space(Side.police)[OBSERVATION]
    assert isinstance(observation, spaces.Dict)
    privileged = observation[PRIVILEGED]
    assert isinstance(privileged, spaces.Dict) and privileged[target.truth].shape == (spots,)  # one value per spot
    assert observation["spots"].shape == (spots, len(POLICE_SPOT_FEATURES))
    assert graphSpec(Side.jack).auxiliary == ()
