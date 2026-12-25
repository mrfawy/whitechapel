import json
from dataclasses import dataclass
from pathlib import Path

from thoth.train import paths
from thoth.train.benchmark.promotion import Promotion

LOG = "log.jsonl"  # in a game's folder of benchmark records


@dataclass(frozen=True)
class BenchmarkLog:
    """A game's benchmark log (training/benchmarks/<game>/log.jsonl), written
    by the benchmark alone and only appended to: a line per promotion
    (Promotion). A record's place, from 1 (0: none, the anchors alone), says
    which pool a score was measured on; nothing is decided from it."""

    game: str

    @property
    def path(self) -> Path:
        return paths.BENCHMARK_RECORDS / self.game / LOG

    def promotions(self) -> list[Promotion]:
        """Every record, oldest first (no log yet: none)."""
        if not self.path.exists():
            return []
        return [Promotion.fromRecord(json.loads(line)) for line in self.path.read_text().splitlines() if line]

    def append(self, promotion: Promotion) -> int:
        """The promotion added at the end; its place."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as log:
            log.write(json.dumps(promotion.record()) + "\n")
        return len(self.promotions())
