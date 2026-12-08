"""The pygame client's tests run under a headless display."""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")  # no window
