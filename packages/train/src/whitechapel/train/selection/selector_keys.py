from dataclasses import dataclass

from whitechapel.core.option import option

FEWEST_VALUES = 2  # the baseline and one to measure against it


@dataclass(frozen=True)
class SelectorKeys:
    """A selection's own keys, next to the run config every candidate shares
    (doc/selectors.md, "The selector config"): the kind of selector, by the
    name it registers (selector_registry.py); the selection's `name` (its
    folder, and the start of its runs' labels); the `values` its kind's key
    takes, one candidate each, as text the kind parses (a table, in a config
    file, is its JSON: core/config_arguments.py); the `baseline`, the label of
    the value the others are measured against; and `parallel`, the trial runs
    at a time."""

    selector: str = option(default="", helpText="the kind of selector, by the name it registers: shaper, network, ...")
    name: str = option(
        default="", helpText="its folder, training/selections/<name>/, and the start of its runs' labels"
    )
    values: tuple[str, ...] = option(default=(), helpText="the values its kind's key takes, one candidate each")
    baseline: str = option(default="", helpText="the label of the value the others are measured against")
    parallel: int = option(default=1, helpText="trial runs at a time, each with the run config's envs")

    def __post_init__(self):
        if not self.name:
            raise ValueError("a selection needs a name: its folder under training/selections/")
        if len(self.values) < FEWEST_VALUES:
            raise ValueError(f"a selection tries {FEWEST_VALUES} values or more, not {len(self.values)}")
        if self.parallel < 1:
            raise ValueError(f"a selection runs at least 1 run at a time, not {self.parallel}")
