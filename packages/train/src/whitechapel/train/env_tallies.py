from typing import Any, Protocol


class EnvTallies(Protocol):
    """The test envs as an EvaluationTracker uses them: an attribute set on every
    env, and read back from each (Tianshou's BaseVectorEnv, or a stand-in in tests)."""

    def set_env_attr(self, key: str, value: Any, /) -> None: ...

    def get_env_attr(self, key: str, /) -> list[Any]: ...
