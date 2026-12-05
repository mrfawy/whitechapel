"""Imported networks (training/imports.py): their names, and the side each plays."""

from pathlib import Path

import pytest

pytest.importorskip("tianshou")  # needs the train group

from agents.paths import SERVER
from tests.toy.toy import GAME
from tests.toy.toy_side import ToySide
from tests.training.league.helpers import saveCheckpoint
from training.imports import importName, importsBySide, playerName


def test_an_imports_name_is_its_league_and_side_its_run_folder_or_its_file_name():
    assert importName(SERVER / "training" / "leagues" / "fast1" / "deploy" / "police.pt") == "import-fast1-police"
    assert importName(SERVER / "training" / "checkpoints" / "run-x" / "best.pt") == "import-run-x"
    assert importName(Path("runs/run-y/last.pt")) == "import-run-y"
    assert importName(Path("seeds/strong.pt")) == "import-strong"


def test_a_players_name_is_a_bots_name_or_an_imports():
    assert playerName("heuristic") == "heuristic"
    assert playerName("training/leagues/fast1/deploy/jack.pt") == "import-fast1-jack"


def test_imports_are_sorted_by_the_side_their_checkpoint_plays(tmp_path):
    runner = str(saveCheckpoint(tmp_path / "a" / "deploy" / "runner.pt", ToySide.runner))
    chaser = str(saveCheckpoint(tmp_path / "a" / "deploy" / "chaser.pt", ToySide.chaser))
    assert importsBySide(GAME, [chaser, runner]) == {ToySide.runner: [runner], ToySide.chaser: [chaser]}
    assert importsBySide(GAME, []) == {ToySide.runner: [], ToySide.chaser: []}
