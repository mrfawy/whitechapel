"""The league's command line (training/league/__main__.py)."""

import pytest

pytest.importorskip("tianshou")  # needs the train group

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
    assert plain.imports == [] and forever == 0 and plain.trainEval == 100


def test_cli_sets_the_base_networks_roles_shares_and_thresholds(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "LEAGUES", tmp_path / "leagues")
    runs = []
    monkeypatch.setattr(cli, "League", recordLeagueRuns(runs))
    cli.main(
        [
            "--name",
            "roles",
            "--no-main-exploiters",
            "--base-jack",
            "seeds/jack.pt",
            "--base-police",
            "seeds/cop.pt",
            "--exploit-gap",
            "0.5",
            "--exploiter-timeout",
            "3",
            "--league-reset-chance",
            "0.5",
            "--nash-share",
            "0.6",
            "--verification-share",
            "0",
        ]
    )
    cli.main(["--name", "defaults"])
    cli.main(["--name", "on", "--no-league-exploiters", "--league-exploiters"])  # the last one counts
    (config, _), (defaults, _), (on, _) = runs
    assert not config.mainExploiters and config.leagueExploiters
    assert (config.baseJack, config.basePolice) == ("seeds/jack.pt", "seeds/cop.pt")
    assert (config.exploitGap, config.exploiterTimeout, config.leagueResetChance) == (0.5, 3, 0.5)
    assert (config.selfPlayShare, config.nashShare, config.verificationShare) == (0.35, 0.6, 0.0)
    assert defaults.mainExploiters and defaults.leagueExploiters
    assert (defaults.baseJack, defaults.basePolice) == (None, None)
    assert (defaults.selfPlayShare, defaults.nashShare, defaults.verificationShare) == (0.35, 0.5, 0.15)
    assert (defaults.exploitGap, defaults.struggleShare, defaults.curriculumShare) == (0.4, 0.4, 0.5)
    assert (defaults.exploiterTimeout, defaults.leagueResetChance) == (2, 0.25)
    assert on.leagueExploiters


def test_cli_takes_the_base_networks_from_a_curriculum(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "LEAGUES", tmp_path / "leagues")
    monkeypatch.setattr(paths, "CURRICULA", tmp_path / "curricula")
    runs = []
    monkeypatch.setattr(cli, "League", recordLeagueRuns(runs))
    cli.main(["--name", "warm", "--curriculum", "warmup1"])
    ((config, _),) = runs
    assert (
        config.baseJack
        == config.base(Side.jack)
        == str(Curriculum.resultOf("warmup1", Side.jack))
        == str(tmp_path / "curricula" / "warmup1" / "jack.pt")
    )
    assert config.basePolice == str(tmp_path / "curricula" / "warmup1" / "police.pt")
    with pytest.raises(SystemExit):
        cli.main(["--name", "warm", "--curriculum", "warmup1", "--base-jack", "seeds/jack.pt"])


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


@pytest.mark.parametrize("look", ["--status", "--report", "--best"])
def test_a_look_at_a_league_that_hasnt_started_shows_its_warm_up_and_creates_nothing(
    tmp_path, monkeypatch, capsys, look
):
    monkeypatch.setattr(paths, "LEAGUES", tmp_path / "leagues")
    monkeypatch.setattr(paths, "CURRICULA", tmp_path / "curricula")
    jack = tmp_path / "curricula" / "warmup1" / "jack"
    jack.mkdir(parents=True)
    (jack / "fixed-night.txt").write_text("fixed-night: PASSED, best 88% (pass at 80%, random 0%)\n")
    cli.main(["--name", "waiting", look])
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("league waiting hasn't started")
    assert lines[1:4] == [
        "warm-up warmup1 (reinforcement):",  # a folder from before plans follows the reinforcement one
        "  jack: 1 of 5 stages done, next: nights-random",
        "    fixed-night: PASSED, best 88% (pass at 80%, random 0%)",
    ]
    assert lines[4] == "  police: 0 of 4 stages done, next: fixed-night"
    assert not (tmp_path / "leagues" / "waiting").exists()  # no empty league left behind


def test_a_look_without_any_warm_up_says_so(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(paths, "LEAGUES", tmp_path / "leagues")
    monkeypatch.setattr(paths, "CURRICULA", tmp_path / "curricula")
    cli.main(["--name", "none", "--status"])
    assert capsys.readouterr().out.splitlines()[1:] == ["no warm-ups on this machine"]
