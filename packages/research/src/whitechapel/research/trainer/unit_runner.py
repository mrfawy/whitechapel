"""Runs a unit's commands one after the other, detached from the research loop,
and writes their exit code to a file once done (LocalTrainer polls for it): a
unit outlives the loop's process, so a restarted loop finds it running or done.

    python -m whitechapel.research.trainer.unit_runner <exit file> -- <command> [-- <command> ...]
"""

import subprocess
import sys
from pathlib import Path

SEPARATOR = "--"


def commandsOf(arguments: list[str]) -> list[list[str]]:
    """The commands between the separators."""
    commands: list[list[str]] = []
    for argument in arguments:
        if argument == SEPARATOR:
            commands.append([])
        elif commands:
            commands[-1].append(argument)
    return [c for c in commands if c]


def main(arguments: list[str]) -> int:
    exitFile = Path(arguments[0])
    code = 0
    for command in commandsOf(arguments[1:]):
        code = subprocess.run(command, check=False).returncode
        if code != 0:
            break
    exitFile.write_text(f"{code}\n")
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
