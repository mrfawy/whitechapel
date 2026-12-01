"""The league's command line (training/league/__main__.py)."""

import pytest

pytest.importorskip("tianshou")  # needs the train group

from rl.networks import NetworkKind, NetworkSpec
from rl.side import Side
from tests.rl.league.helpers import networkVsBots, newLeague, recordLeagueRuns
from training import paths
from training.curriculum.curriculum import Curriculum
from training.league import __main__ as cli
from training.league.models import PlayerKind
from training.league.registry import Registry
from training.league.standings import standings


def test_cli_imports_take_several_checkpoints(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "LEAGUES", tmp_path / "leagues")
    runs = []
    monkeypatch.setattr(cli, "League", recordLeagueRuns(runs))
    cli.main(["--name", "cli", "--generations", "2", "--imports", "a.pt", "b/best.pt", "--max-networks", "5"])
    cli.main(["--name", "plain"])
    (config, generations), (plain, forever) = runs
    assert config.imports == ["a.pt", "b/best.pt"] and generations == 2
    assert config.maxNetworks == 5 and config.folder == tmp_path / "leagues" / "cli"
    assert plain.imports == [] and forever == 0 and plain.network == NetworkSpec() and plain.trainEval == 40


def test_cli_swaps_the_plain_networks(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "LEAGUES", tmp_path / "leagues")
    runs = []
    monkeypatch.setattr(cli, "League", recordLeagueRuns(runs))
    cli.main(["--name", "gat", "--net", "gat", "--layers", "2"])
    ((config, _),) = runs
    assert config.network == NetworkSpec(NetworkKind.gat, hidden=64, layers=2)


def test_cli_sets_the_roles_start_checkpoints_and_shares(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "LEAGUES", tmp_path / "leagues")
    runs = []
    monkeypatch.setattr(cli, "League", recordLeagueRuns(runs))
    cli.main(
        [
            "--name",
            "roles",
            "--no-exploiters",
            "--start-jack",
            "seeds/jack.pt",
            "--start-police",
            "seeds/cop.pt",
            "--exploiter-target",
            "0.8",
            "--exploiter-span",
            "5",
            "--nash-share",
            "0.5",
            "--uniform-share",
            "0",
        ]
    )
    cli.main(["--name", "defaults"])
    cli.main(["--name", "on", "--no-exploiters", "--exploiters"])  # the last one counts
    (config, _), (defaults, _), (on, _) = runs
    assert not config.exploiters and (config.startJack, config.startPolice) == ("seeds/jack.pt", "seeds/cop.pt")
    assert (config.exploiterTarget, config.exploiterSpan, config.nashShare, config.uniformShare) == (0.8, 5, 0.5, 0.0)
    assert (config.mainShare, config.exploiterShare) == (0.2, 0.2)
    assert defaults.exploiters and (defaults.startJack, defaults.startPolice) == (None, None)
    assert (defaults.nashShare, defaults.mainShare, defaults.exploiterShare, defaults.uniformShare) == (
        0.4,
        0.2,
        0.2,
        0.2,
    )
    assert (defaults.exploiterTarget, defaults.exploiterSpan) == (0.7, 3)
    assert on.exploiters


def test_cli_starts_both_mains_from_a_curriculum(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "LEAGUES", tmp_path / "leagues")
    monkeypatch.setattr(paths, "CURRICULA", tmp_path / "curricula")
    runs = []
    monkeypatch.setattr(cli, "League", recordLeagueRuns(runs))
    cli.main(["--name", "warm", "--curriculum", "warmup1"])
    ((config, _),) = runs
    assert (
        config.startJack
        == str(Curriculum.resultOf("warmup1", Side.jack))
        == str(tmp_path / "curricula" / "warmup1" / "jack.pt")
    )
    assert config.startPolice == str(tmp_path / "curricula" / "warmup1" / "police.pt")
    with pytest.raises(SystemExit):
        cli.main(["--name", "warm", "--curriculum", "warmup1", "--start-jack", "seeds/jack.pt"])


def test_cli_status_prints_the_standings(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(paths, "LEAGUES", tmp_path / "leagues")
    r = Registry(paths.registryPath(tmp_path / "leagues" / "shown"))
    r.addPlayer(Side.jack, PlayerKind.bot, "evasive")
    r.addPlayer(Side.police, PlayerKind.network, "run-1", path="run-1/best.pt")
    cli.main(["--name", "shown", "--status"])
    printed = capsys.readouterr().out
    assert printed == standings(r) + "\n"
    assert "evasive" in printed and "run-1/best.pt" in printed


def test_cli_best_exports_the_pick(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(paths, "LEAGUES", tmp_path / "leagues")
    monkeypatch.setattr(paths, "DEPLOY", tmp_path / "deploy")
    lg = newLeague(tmp_path, score=networkVsBots, name="cli-best", location=tmp_path / "leagues" / "cli-best")
    lg.run(generations=1)
    lg.registry.close()
    cli.main(["--name", "cli-best", "--best"])
    out = capsys.readouterr().out
    assert "deployment pick" in out
    assert (tmp_path / "deploy" / "cli-best" / "jack.pt").exists() and (
        tmp_path / "deploy" / "cli-best" / "police.pt"
    ).exists()
