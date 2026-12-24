import argparse
from typing import NoReturn


class SettingsParser(argparse.ArgumentParser):
    """A probe's settings read like a command's options (core/config_options.py),
    whether they were typed or come from a config's table: a value argparse
    refuses is a ValueError, which the command or the config's reader says
    in one sentence, instead of argparse's exit."""

    def error(self, message: str) -> NoReturn:
        raise ValueError(f"{self.prog}: {message}")
