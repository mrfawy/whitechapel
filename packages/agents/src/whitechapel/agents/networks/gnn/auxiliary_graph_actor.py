import torch
from torch import nn

from whitechapel.agents.networks.auxiliary_learner import AUXILIARY_HEADS
from whitechapel.agents.networks.auxiliary_loss import AuxiliaryLoss
from whitechapel.agents.networks.gnn.aggregation import Aggregation
from whitechapel.agents.networks.gnn.auxiliary_head import AuxiliaryHead
from whitechapel.agents.networks.gnn.graph_actor import GraphActor
from whitechapel.agents.networks.gnn.graph_shape import GraphShape
from whitechapel.agents.networks.gnn.node_inputs import nodeInputs, nodeSizes
from whitechapel.agents.networks.tensors import asTensor, deviceOf
from whitechapel.core.auxiliary_target import AuxiliaryTarget
from whitechapel.core.graph_spec import GraphSpec
from whitechapel.core.observation_keys import OBSERVATION, PRIVILEGED


class AuxiliaryGraphActor(GraphActor):
    """A GraphActor with a head per auxiliary target its graph declares
    (GraphSpec.auxiliary, doc/auxiliary-heads.md), on the node embeddings the
    actor computes anyway, so learning the targets shapes what it plays from.
    It plays as a GraphActor does: only training asks for `auxiliaryLoss`, the
    one place the truth (the observation's privileged part) is read. The heads
    are `auxiliaryHeads.<target>` in its weights (auxiliary_learner.py)."""

    def __init__(
        self,
        observationSpace,
        graph: GraphSpec,
        actions: int,
        shape: GraphShape = GraphShape(),
        aggregation: Aggregation = Aggregation.mean,
    ):
        super().__init__(observationSpace, graph, actions, shape, aggregation)
        features, _, _ = nodeSizes(observationSpace, graph, privileged=False)
        columns = dict(zip((t.name for t in graph.nodeTypes), features, strict=True))
        for target in graph.auxiliary:
            if target.prior is not None and target.prior >= columns[target.nodeType]:
                raise ValueError(
                    f"target {target.name}: its prior is column {target.prior}, and a {target.nodeType} has "
                    f"{columns[target.nodeType]} features"
                )
        heads = {target.name: AuxiliaryHead(shape.hidden, prior=target.prior is not None) for target in graph.auxiliary}
        setattr(self, AUXILIARY_HEADS, nn.ModuleDict(heads))

    def auxiliaryLoss(self, obs) -> AuxiliaryLoss:
        """Each target's cross-entropy against the truth, over the observations
        where it is known, and the actor's logits from the same pass."""
        nodes, globals_ = nodeInputs(obs, self.graph, privileged=False, device=deviceOf(self))
        h = self.net(nodes, globals_)
        byType = self.net.byType(h)
        tables = dict(zip((t.name for t in self.graph.nodeTypes), nodes, strict=True))
        losses = {}
        for target in self.graph.auxiliary:
            loss = self._targetLoss(target, byType[target.nodeType], tables[target.nodeType], obs)
            if loss is not None:
                losses[target.name] = loss
        total = sum(losses.values(), start=torch.zeros((), device=h.device))
        parts = {name: loss.item() for name, loss in losses.items()}
        return AuxiliaryLoss(total, self._maskedLogits(obs, h, globals_), parts)

    def auxiliaryPredictions(self, obs) -> dict[str, torch.Tensor]:
        """Each target's distribution over its nodes, (B, nodes), from what the
        side observes alone: what the heads predict where it plays."""
        nodes, globals_ = nodeInputs(obs, self.graph, privileged=False, device=deviceOf(self))
        byType = self.net.byType(self.net(nodes, globals_))
        tables = dict(zip((t.name for t in self.graph.nodeTypes), nodes, strict=True))
        return {
            target.name: self._logp(target, byType[target.nodeType], tables[target.nodeType]).exp()
            for target in self.graph.auxiliary
        }

    def _targetLoss(self, target: AuxiliaryTarget, h: torch.Tensor, features: torch.Tensor, obs) -> torch.Tensor | None:
        """The target's mean -log p of the truth where it is known; None where it is known nowhere."""
        logp = self._logp(target, h, features)
        truth = asTensor(obs[OBSERVATION][PRIVILEGED][target.truth], h.device)
        known = truth.sum(dim=1) > 0
        if not bool(known.any()):
            return None
        return -(logp * truth).sum(dim=1)[known].mean()

    def _logp(self, target: AuxiliaryTarget, h: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        """The target's head on its node type's embeddings and features: (B, nodes) log-probabilities."""
        head = getattr(self, AUXILIARY_HEADS)[target.name]
        prior = features[:, :, target.prior] if target.prior is not None else None
        return head(h, prior)
