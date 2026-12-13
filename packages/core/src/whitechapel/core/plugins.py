"""The installed plugin packages: each names, in the "whitechapel.plugins"
entry-point group of its pyproject.toml, the module that registers its games,
policies and other plugins when imported (core/registry.py):

    [project.entry-points."whitechapel.plugins"]
    whitechapel = "whitechapel.env.rl"

Installing a package is all a new game needs; its names are on its classes."""

import importlib
from functools import cache
from importlib.metadata import entry_points

PLUGINS_GROUP = "whitechapel.plugins"


@cache
def loadPlugins() -> None:
    """Import every installed plugin module, once a process: a registry's every
    lookup asks for them, and the installed packages don't change while it runs."""
    for entry in entry_points(group=PLUGINS_GROUP):
        importlib.import_module(entry.value)
