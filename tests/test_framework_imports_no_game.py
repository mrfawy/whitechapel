"""The framework knows no game: no module of its
packages imports a game's, and none of them depends on a game's distribution.
A game reaches the framework only by registering into its entry-point groups."""

import ast
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FRAMEWORK = ("core", "telemetry", "agents", "probes", "train", "research")
GAME_NAMESPACES = frozenset({"whitechapel", "toychase", "connectfour"})
GAME_DISTRIBUTIONS = ("whitechapel", "toy-chase", "connect-four")


def frameworkSources() -> list[Path]:
    """Every Python file of the framework's packages' code (not their tests, which play the toy chase)."""
    return sorted(path for name in FRAMEWORK for path in (ROOT / "packages" / name / "src").rglob("*.py"))


def importedModules(source: Path) -> list[str]:
    """The absolute modules a file imports, at any depth of its code."""
    modules = []
    for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"), filename=str(source))):
        if isinstance(node, ast.Import):
            modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module is not None:
            modules.append(node.module)
    return modules


def gameImports(source: Path) -> list[str]:
    """The modules of a game's namespace that a file imports."""
    return [module for module in importedModules(source) if module.split(".")[0] in GAME_NAMESPACES]


def dependencies(package: str) -> list[str]:
    """The distributions a framework package's pyproject.toml depends on."""
    with (ROOT / "packages" / package / "pyproject.toml").open("rb") as file:
        return tomllib.load(file)["project"]["dependencies"]


def test_no_framework_module_imports_a_game():
    sources = frameworkSources()
    assert sources, "the framework's sources were not found"
    offenders = {str(source.relative_to(ROOT)): gameImports(source) for source in sources if gameImports(source)}
    assert offenders == {}


def test_no_framework_package_depends_on_a_game():
    offenders = {
        package: [dependency for dependency in dependencies(package) if dependency.startswith(GAME_DISTRIBUTIONS)]
        for package in FRAMEWORK
    }
    assert offenders == dict.fromkeys(FRAMEWORK, [])
