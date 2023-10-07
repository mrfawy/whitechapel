from typing import Any, Dict, Tuple
from tianshou.utils.net.discrete import Actor
import torch


class PoliceActorNet(Actor):
    def __init__(self, core_net, action_shape, device):
        super(PoliceActorNet, self).__init__(core_net, action_shape, device=device)

    def forward(
        self,
        batch: Any,
        state: Any = None,
        info: Dict[str, Any] = {},
    ) -> Tuple[torch.Tensor, Any]:
        logits, hidden = self.preprocess(batch, state)
        logits = self.last(logits)

        # apply mask
        mask = torch.as_tensor(batch.mask)
        logits[~mask] = -np.inf
        probs = logits
        return probs, hidden
