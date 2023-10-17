from tianshou.policy.modelfree.ppo import ActorCritic, PPOPolicy
from tianshou.utils.net.discrete import Actor, Critic
import torch
from cust_env.adapter.JackAdapter import JackAdapter
from cust_env.adapter.PoliceAdapter import PoliceAdapter

from cust_env.net.jack.JackCoreNet import JackCoreNet
from cust_env.net.jack.JackActorNet import JackActorNet
from cust_env.net.jack.JackCriticNet import JackCriticNet

from cust_env.net.police.PoliceCoreNet import PoliceCoreNet
from cust_env.net.police.PoliceActorNet import PoliceActorNet
from cust_env.net.police.PoliceCriticNet import PoliceCriticNet
from Game import Game


class PolicyFactory:
    """docstring for PoliciesFactory:"""

    def __init__(self):
        super(PolicyFactory, self).__init__()

        g = Game()
        self.jackAdapter = JackAdapter(g.trackingFacade, g.graphFacade)
        self.policeAdapter = PoliceAdapter(g.trackingFacade, g.graphFacade)

    def getLearnablePolicy(self, actor: Actor, critic: Critic, lr=1e-4):
        optim = torch.optim.Adam(
            ActorCritic(actor, critic).parameters(), lr=lr, eps=1e-4
        )
        # define policy
        dist = lambda p: torch.distributions.Categorical(logits=p)
        agent_learn = PPOPolicy(actor, critic, optim, dist)
        return agent_learn

    def getJackPolicy(self, device):
        core = JackCoreNet(self.jackAdapter, device)
        actor = JackActorNet(core, self.jackAdapter, device)
        critic = JackCriticNet(core, device)
        return self.getLearnablePolicy(actor, critic)

    def getPolicePolicy(self, device):
        core = PoliceCoreNet(self.policeAdapter, device)
        actor = PoliceActorNet(core, self.policeAdapter, device)
        critic = PoliceCriticNet(core, device)
        return self.getLearnablePolicy(actor, critic)
