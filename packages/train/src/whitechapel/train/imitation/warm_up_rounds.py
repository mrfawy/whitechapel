import json
import shutil
from dataclasses import asdict
from pathlib import Path

from whitechapel.train.imitation.demonstrations import Demonstrations
from whitechapel.train.imitation.round_record import RoundRecord

STUDENT, TRAINING, HOLDOUT, ROUNDS = "student.pt", "training.npz", "holdout.npz", "rounds.json"


class WarmUpRounds:
    """What a warm-up's finished rounds left for the next one, in its folder:
    the student after the last round (STUDENT), every decision recorded so far,
    split as the last round trained on them (TRAINING, HOLDOUT), and each round's
    record (ROUNDS). A round runs in one process and the next may run in
    another, after someone has judged it (the research loop's crew, or the
    warm-up's own rule)."""

    def __init__(self, folder: Path):
        self.folder = Path(folder)

    @property
    def student(self) -> Path:
        return self.folder / STUDENT

    def records(self) -> list[RoundRecord]:
        """The finished rounds' records, in order (none before the first)."""
        path = self.folder / ROUNDS
        return [RoundRecord(**r) for r in json.loads(path.read_text())] if path.exists() else []

    def recordings(self) -> tuple[Demonstrations, Demonstrations]:
        """Every decision recorded so far: the training part and the held-out part."""
        return Demonstrations.load(self.folder / TRAINING), Demonstrations.load(self.folder / HOLDOUT)

    def keep(self, training: Demonstrations, holdout: Demonstrations, record: RoundRecord) -> None:
        """A finished round's recordings and record (its student is saved at `student`)."""
        training.save(self.folder / TRAINING)
        holdout.save(self.folder / HOLDOUT)
        records = [*self.records(), record]
        (self.folder / ROUNDS).write_text(json.dumps([asdict(r) for r in records], indent=1) + "\n")

    def clear(self) -> None:
        """Gone once the warm-up is finished: its network is the result."""
        shutil.rmtree(self.folder, ignore_errors=True)
