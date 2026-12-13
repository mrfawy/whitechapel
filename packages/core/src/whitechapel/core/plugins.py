"""The installed plugin packages: each names, in the "whitechapel.plugins"
entry-point group of its pyproject.toml, the module that registers its games,
policies and other plugins when imported (core/registry.py):

    [project.entry-points."whitechapel.plugins"]
    whitechapel = "whitechapel.env.rl"

Installing a package is all a new game needs; its names are on its classes."""

import importlib
from importlib.metadata import entry_points

PLUGINS_GROUP = "whitechapel.plugins"

_loaded: list[str] = []  # the plugin modules imported so far


def loadPlugins() -> None:
    """Import every installed plugin module, once each."""
    for entry in entry_points(group=PLUGINS_GROUP):
        if entry.value not in _loaded:
            importlib.import_module(entry.value)
            _loaded.append(entry.value)
