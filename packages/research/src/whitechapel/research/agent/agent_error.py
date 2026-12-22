class AgentError(RuntimeError):
    """An agent gave no answer: it ran past its deadline or its command failed.
    The orchestrator answers it with the step's safe default."""
