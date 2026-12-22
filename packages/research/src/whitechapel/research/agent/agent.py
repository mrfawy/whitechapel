from typing import Protocol

from whitechapel.research.agent.agent_job import AgentJob


class Agent(Protocol):
    """A model with tool use, given a job; its final answer is JSON its caller
    checks against its contract. Raises AgentError when it can't answer in time."""

    def run(self, job: AgentJob) -> str: ...
