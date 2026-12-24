from dataclasses import dataclass

from whitechapel.train.train_config import TrainConfig


@dataclass(frozen=True)
class SelectionPlan:
    """What a selection tries, as its report and curves say it: its kind and
    name, the key it varies (as its config names it), its candidates' labels in
    their order, the baseline among them, the run they share, and their
    preparation (its name, "warm-up", and the first candidate's preparation run;
    None: they have none)."""

    kind: str
    name: str
    varied: str
    labels: tuple[str, ...]
    baseline: str
    shared: TrainConfig
    preparationName: str = ""
    preparation: TrainConfig | None = None
