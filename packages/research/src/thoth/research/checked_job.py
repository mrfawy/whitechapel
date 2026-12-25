from dataclasses import dataclass


@dataclass(frozen=True)
class CheckedJob:
    """A job's config, read and checked before the job is added: its label and
    the decisions it declares it will train."""

    label: str
    cost: int
