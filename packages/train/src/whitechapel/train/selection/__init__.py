"""Selections (doc/selectors.md): a run config with one setting varied over
values, one trial run per value, each judged against a baseline beyond noise.
The base class, Selector (selector.py), does all of it; each kind of selector
(registered in SELECTORS: selector_registry.py) says only the key it varies,
how its values parse and are labelled, and how a candidate is prepared before
its trial (not at all, by default)."""
