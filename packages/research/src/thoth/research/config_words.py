from dataclasses import dataclass
from typing import Any

from thoth.research.study_setup import StudySetup
from thoth.train.benchmark.contestant import specName
from thoth.train.weighted_opponent import WEIGHT_MARK


@dataclass(frozen=True)
class ConfigWords:
    """A config's values as a study's report shows them: an agent of the
    study's by its job's number (`#13`, a weight kept: `#13:2`), any other
    path from the study's folder, a list item by item."""

    setup: StudySetup
    names: dict[str, str]  # each of the study's agents, by its spec, and its job's number

    def words(self, value: Any) -> str:
        if isinstance(value, list):
            return "[" + ", ".join(self.words(item) for item in value) + "]"
        if not isinstance(value, str):
            return str(value)
        spec, mark, weight = value.partition(WEIGHT_MARK)
        named = self.names.get(specName(spec))
        return named + mark + weight if named is not None else self.setup.inStudy(value)
