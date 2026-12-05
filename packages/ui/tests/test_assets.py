"""The images the pygame client draws: the web client's files (ui/assets.py)."""

import re
from pathlib import Path

from whitechapel.ui import assets


def test_every_image_the_client_draws_is_a_web_client_file():
    source = Path(assets.__file__).parent
    names = {name for f in source.rglob("*.py") for name in re.findall(r'image\("([^"]+)"', f.read_text())}
    assert names and all((assets.IMAGES / name).is_file() for name in names)
