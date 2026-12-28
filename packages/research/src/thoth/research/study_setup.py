from dataclasses import dataclass
from pathlib import Path, PurePath

from thoth.agents.paths import portable
from thoth.core.game import Game

RUNS, LEAGUES = "runs", "leagues"  # a study's job folders, a folder per job named by its label


@dataclass(frozen=True)
class StudySetup:
    """What a study is made of, apart from its board: the game, and the
    study's folder (training/research/<game>/), whose runs/ and leagues/ hold
    its jobs' folders, each named by the job's label."""

    game: Game
    folder: Path

    def inStudy(self, path: str) -> str:
        """A path within the study's folder, if it is in it; any other as it is."""
        inside, folder = PurePath(path), PurePath(portable(self.folder))
        return str(inside.relative_to(folder)) if inside.is_relative_to(folder) else path

    @property
    def runsFolder(self) -> Path:
        return self.folder / RUNS

    @property
    def leaguesFolder(self) -> Path:
        return self.folder / LEAGUES
