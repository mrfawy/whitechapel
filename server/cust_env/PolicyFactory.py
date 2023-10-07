from tianshou.policy.modelfree.ppo import ActorCritic, PPOPolicy
from tianshou.utils.net.discrete import Actor, Critic
import torch

from cust_env.net.jack.JackCoreNet import JackCoreNet


class PoliciesFactory:
    """docstring for PoliciesFactory:"""

    def __init__(self):
        super(PoliciesFactory, self).__init__()

    def getLearnablePolicy(self, actor: Actor, critic: Critic):
        optim = torch.optim.Adam(
            ActorCritic(actor, critic).parameters(), lr=args.lr, eps=1e-4
        )
        # define policy
        dist = lambda p: torch.distributions.Categorical(logits=p)
        agent_learn = PPOPolicy(actor, critic, optim, dist)
        return agent_learn

    def getJackPolicy(self):
        core = JackCoreNet()
        actor = JackActorNet(core)
        critic = JackCriticNet()
        return getLearnablePolicy(args, actor, critic)

    def getPolicePolicy(self):
        core = PoliceCoreNet()
        actor = PoliceActorNet(core)
        critic = PoliceCriticNet()
        return getLearnablePolicy(args, actor, critic)
