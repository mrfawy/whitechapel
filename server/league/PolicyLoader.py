from typing import Optional

from tianshou.policy import BasePolicy
from tianshou.policy.multiagent.mapolicy import MultiAgentPolicyManager
from cust_env.ModelBank import ModelBank


class PolicyLoader(object):
    def __init__(self):
        super(PolicyLoader, self).__init__()
        self.modelBank = ModelBank()

    def get_agents(
        self,
        env,
        jack_pol_id: Optional[str] = None,
        police_pol_id: Optional[str] = None,
    ) -> BasePolicy:
        agent_jack = self.modelBank.loadJack(jack_pol_id)
        agent_police = self.modelBank.loadPolice(police_pol_id)

        # follow enum order of TrainableAgent
        agents = [agent_jack, agent_police]
        policy = MultiAgentPolicyManager(agents, env)
        return policy
