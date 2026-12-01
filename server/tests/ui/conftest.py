"""The pygame client's tests run under a headless display, and only with the ui group installed."""

import importlib.util
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")  # no window

if importlib.util.find_spec("pygame") is None:  # uv sync --group ui
    collect_ignore = ["test_client.py", "test_event_log.py"]
