from dataclasses import dataclass

from whitechapel.train.train_config import TrainConfig


@dataclass(frozen=True)
class Candidate:
    """One value of a selection: its label, its trial's run (the shared run
    with the value set, labelled `<name>-<label>`) and the run that prepares it,
    whose network the trial starts from (None: it has none). Both runs get the
    selection's seed when they run."""

    label: str
    run: TrainConfig
    preparation: TrainConfig | None = None
