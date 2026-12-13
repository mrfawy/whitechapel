"""Checkpoints in a config's roles (train/imports.py): their names."""

from pathlib import Path

from whitechapel.agents.paths import ROOT
from whitechapel.train.imports import importName, playerName


def test_an_imports_name_is_its_league_and_side_its_run_folder_or_its_file_name():
    assert importName(ROOT / "training" / "leagues" / "fast1" / "deploy" / "police.pt") == "import-fast1-police"
    assert importName(ROOT / "training" / "checkpoints" / "run-x" / "best.pt") == "import-run-x"
    assert importName(Path("runs/run-y/last.pt")) == "import-run-y"
    assert importName(Path("seeds/strong.pt")) == "import-strong"


def test_a_players_name_is_a_bots_name_or_an_imports():
    assert playerName("heuristic") == "heuristic"
    assert playerName("training/leagues/fast1/deploy/jack.pt") == "import-fast1-jack"
