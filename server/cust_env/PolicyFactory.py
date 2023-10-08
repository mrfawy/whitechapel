from tianshou.policy.modelfree.ppo import ActorCritic, PPOPolicy
from tianshou.utils.net.discrete import Actor, Critic
import torch

from cust_env.net.jack.JackCoreNet import JackCoreNet
from cust_env.net.jack.JackActorNet import JackActorNet
from cust_env.net.jack.JackCriticNet import JackCriticNet

from cust_env.net.police.PoliceCoreNet import PoliceCoreNet
from cust_env.net.police.PoliceActorNet import PoliceActorNet
from cust_env.net.police.PoliceCriticNet import PoliceCriticNet


class PolicyFactory:
    """docstring for PoliciesFactory:"""

    def __init__(self):
        super(PolicyFactory, self).__init__()

    def getLearnablePolicy(self, actor: Actor, critic: Critic, lr=1e-4):
        optim = torch.optim.Adam(
            ActorCritic(actor, critic).parameters(), lr=lr, eps=1e-4
        )
        # define policy
        dist = lambda p: torch.distributions.Categorical(logits=p)
        agent_learn = PPOPolicy(actor, critic, optim, dist)
        return agent_learn

    def getJackPolicy(self, device):
        core = JackCoreNet(device)
        actor = JackActorNet(core, device)
        critic = JackCriticNet(core, device)
        return self.getLearnablePolicy(actor, critic)

    def getPolicePolicy(self, device):
        core = PoliceCoreNet(device)
        actor = PoliceActorNet(core, device)
        critic = PoliceCriticNet(core, device)
        return self.getLearnablePolicy(actor, critic)
