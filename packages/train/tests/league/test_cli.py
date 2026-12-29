"""The league's command line (train/league/__main__.py)."""

import pytest

from packages.train.tests.league.helpers import GAME, networkVsBots, newLeague
from thoth.agents.networks import NetworkSpec
from thoth.train import paths
from thoth.train.auxiliary_config import AuxiliaryConfig
from thoth.train.league import __main__ as cli
from thoth.train.league.league_config import LeagueConfig
from thoth.train.league.league_side import LeagueSide
from thoth.train.league.models import PlayerKind
from thoth.train.league.registry import Registry
from thoth.train.league.standings import standings
from thoth.train.ppo_config import PPOConfig
from thoth.train.ppo_schedule import PPOSchedule
from thoth.train.side_roles import SideRoles
from thoth.train.testing.league_cli import recordLeagueRuns
from toychase.toy import GAME_OPTION
from toychase.toy_rewards import ToyRewards
from toychase.toy_side import ToySide

NEW_BASES = ["--runner-base", "new", "--chaser-base", "new"]  # every league names its bases


def main(argv: list[str]) -> None:
    """The league's command on the toy game."""
    cli.main([*GAME_OPTION, *argv])


def test_cli_sets_each_sides_pool_and_benchmark(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "LEAGUES", tmp_path / "leagues")
    runs = []
    monkeypatch.setattr(cli, "League", recordLeagueRuns(runs))
    roles = ["--runner-pool", "greedy", "a.pt", "--chaser-benchmark", "cheater"]
    main(["--name", "cli", "--generations", "2", *roles, "--eval-games", "5", *NEW_BASES])
    main(["--name", "plain", *NEW_BASES])
    (config, generations), (plain, forever) = runs
    runner, chaser = config.side(ToySide.runner), config.side(ToySide.chaser)
    assert runner.roles == SideRoles(pool=("greedy", "a.pt")) and generations == 2
    assert (chaser.roles, chaser.benchmark, runner.benchmark) == (SideRoles(), "cheater", None)
    assert config.evalGames == 5 and config.folder == tmp_path / "leagues" / "cli"
    assert all(plain.side(side).roles == SideRoles() for side in ToySide)  # nothing unless the config says
    assert forever == 0 and plain.trainEval == 100


def test_a_league_side_has_no_patience_its_runs_train_their_whole_budget(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(paths, "LEAGUES", tmp_path / "leagues")
    monkeypatch.setattr(cli, "League", recordLeagueRuns([]))
    file = tmp_path / "league.toml"
    file.write_text('name = "patient"\n[runner.ppo]\npatience = 3\n')
    with pytest.raises(SystemExit):
        main(["--config", str(file), *NEW_BASES])
    assert "no such option: runner-ppo-patience" in capsys.readouterr().err
    with pytest.raises(ValueError, match="a league run trains its role's whole budget: no patience"):
        LeagueSide(schedule=PPOSchedule(patience=3))


def test_cli_sets_each_sides_rewards_from_the_games_keys_and_its_own(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "LEAGUES", tmp_path / "leagues")
    runs = []
    monkeypatch.setattr(cli, "League", recordLeagueRuns(runs))
    file = tmp_path / "league.toml"
    file.write_text('name = "rewards"\n[rewards]\noutcome = 2.0\n[runner.rewards]\nshaper = "home"\n')
    main(["--config", str(file), "--chaser-rewards-gamma", "0.9", *NEW_BASES])
    [(config, _)] = runs
    assert config.side(ToySide.runner).rewards == ToyRewards(outcome=2.0, runnerShaper="home")
    assert config.side(ToySide.chaser).rewards == ToyRewards(outcome=2.0, gammaChaser=0.9)
    with pytest.raises(ValueError, match="the chaser has no shaper 'home'"):
        main(["--name", "bad", "--chaser-rewards-shaper", "home", *NEW_BASES])  # the runner's shaper


def test_cli_sets_the_bases_roles_shares_and_thresholds(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "LEAGUES", tmp_path / "leagues")
    runs = []
    monkeypatch.setattr(cli, "League", recordLeagueRuns(runs))
    main(
        [
            "--name",
            "roles",
            "--no-main-exploiters",
            "--runner-base",
            "seeds/runner.pt",
            "--chaser-base",
            "seeds/chaser.pt",
            "--exploit-gap",
            "0.5",
            "--exploiter-timeout",
            "3",
            "--league-reset-chance",
            "0.5",
            "--pfsp-share",
            "0.6",
            "--verification-share",
            "0",
        ]
    )
    main(["--name", "defaults", *NEW_BASES])
    main(["--name", "on", "--no-league-exploiters", "--league-exploiters", *NEW_BASES])  # the last one counts
    (config, _), (defaults, _), (on, _) = runs
    assert not config.mainExploiters and config.leagueExploiters
    assert [config.base(side) for side in ToySide] == ["seeds/runner.pt", "seeds/chaser.pt"]
    assert (config.exploitGap, config.exploiterTimeout, config.leagueResetChance) == (0.5, 3, 0.5)
    assert (config.selfPlayShare, config.pfspShare, config.verificationShare) == (0.35, 0.6, 0.0)
    assert defaults.mainExploiters and defaults.leagueExploiters
    assert [defaults.base(side) for side in ToySide] == ["new", "new"]
    assert (defaults.selfPlayShare, defaults.pfspShare, defaults.verificationShare) == (0.35, 0.5, 0.15)
    assert (defaults.exploitGap, defaults.struggleShare, defaults.curriculumShare) == (0.4, 0.4, 0.5)
    assert (defaults.exploiterTimeout, defaults.leagueResetChance) == (2, 0.25)
    assert on.leagueExploiters


def test_cli_sets_each_sides_budgets_and_defaults_them_to_the_same(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "LEAGUES", tmp_path / "leagues")
    runs = []
    monkeypatch.setattr(cli, "League", recordLeagueRuns(runs))
    main(["--name", "chasers", "--runner-main-budget", "0", "--runner-exploiter-budget", "0", *NEW_BASES])
    main(["--name", "even", *NEW_BASES])
    (chasers, _), (even, _) = runs

    def budgetsOf(config: LeagueConfig) -> list[tuple[int, int]]:
        return [(config.side(side).mainBudget, config.side(side).exploiterBudget) for side in ToySide]

    assert budgetsOf(chasers) == [(0, 0), (150_000, 50_000)]
    assert budgetsOf(even) == [(150_000, 50_000)] * 2


def test_cli_sets_each_sides_ppo_settings_from_a_config_files_side_table(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "LEAGUES", tmp_path / "leagues")
    runs = []
    monkeypatch.setattr(cli, "League", recordLeagueRuns(runs))
    file = tmp_path / "league.toml"
    file.write_text('name = "sides"\n[chaser.ppo]\ngae-lambda = 0.99\ncollect-steps = 16384\nbuffer = 16384\n')
    main(["--config", str(file), "--runner-ppo-learning-rate", "1e-4", *NEW_BASES])
    [(config, _)] = runs
    assert config.side(ToySide.chaser).ppo == PPOConfig(gaeLambda=0.99, collectSteps=16384, buffer=16384)
    assert config.side(ToySide.runner).ppo == PPOConfig(learningRate=1e-4)


def test_cli_sets_each_sides_auxiliary_step_and_whether_its_base_has_heads(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "LEAGUES", tmp_path / "leagues")
    runs = []
    monkeypatch.setattr(cli, "League", recordLeagueRuns(runs))
    file = tmp_path / "league.toml"
    file.write_text('name = "heads"\n[chaser.auxiliary]\npasses = 1\nclone-weight = 0.5\n')
    file.write_text(file.read_text() + "[chaser.actor]\nauxiliary = true\n")
    main(
        [
            "--config",
            str(file),
            "--runner-auxiliary-learning-rate",
            "1e-4",
            *NEW_BASES,
            "--chaser-base",
            "seeds/chaser.pt",
        ]
    )
    [(config, _)] = runs
    chaser, runner = config.side(ToySide.chaser), config.side(ToySide.runner)
    assert chaser.auxiliary == AuxiliaryConfig(passes=1, cloneWeight=0.5)
    assert runner.auxiliary == AuxiliaryConfig(learningRate=1e-4)
    assert (chaser.heads, runner.heads) == (True, None)  # the runner's base as it is


def test_a_budget_is_never_negative():
    with pytest.raises(ValueError, match="0 or more"):
        LeagueSide(mainBudget=-1)


def test_a_new_base_is_a_network_of_the_sides_actor_and_critic_shape(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "LEAGUES", tmp_path / "leagues")
    runs = []
    monkeypatch.setattr(cli, "League", recordLeagueRuns(runs))
    shape = ["--runner-actor-net", "mlp", "--runner-actor-hidden", "16", "--chaser-actor-layers", "3"]
    main(["--name", "new", *NEW_BASES, *shape, "--chaser-critic-hidden", "4"])
    [(config, _)] = runs
    runner, chaser = config.side(ToySide.runner), config.side(ToySide.chaser)
    assert runner.network == NetworkSpec.of("mlp", hidden=16)
    assert chaser.network == NetworkSpec.of(layers=3, critic=NetworkSpec.of(layers=3, hidden=4))


def test_a_league_that_names_no_base_is_refused_before_its_folder_is_made(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "LEAGUES", tmp_path / "leagues")
    runs = []
    monkeypatch.setattr(cli, "League", recordLeagueRuns(runs))
    with pytest.raises(
        ValueError, match=r'names no chaser base: set base in its \[chaser\] table, a checkpoint or "new"'
    ):
        main(["--name", "baseless", "--runner-base", "new"])
    assert not runs and not (tmp_path / "leagues" / "baseless").exists()


def test_cli_status_prints_the_standings(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(paths, "LEAGUES", tmp_path / "leagues")
    r = Registry(paths.registryPath(tmp_path / "leagues" / "shown"))
    r.population.add(ToySide.runner, PlayerKind.bot, "greedy")
    r.population.add(ToySide.chaser, PlayerKind.network, "run-1", path="run-1/best.pt")
    main(["--name", "shown", "--status"])
    printed = capsys.readouterr().out
    assert printed == standings(r, GAME.sides, LeagueConfig.worstCaseGames) + "\n"
    assert "greedy" in printed and "run-1/best.pt" in printed


def test_cli_best_exports_the_pick(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(paths, "LEAGUES", tmp_path / "leagues")
    lg = newLeague(tmp_path, score=networkVsBots, name="cli-best", location=tmp_path / "leagues" / "cli-best")
    lg.run(generations=1)
    lg.registry.close()
    main(["--name", "cli-best", "--best"])
    out = capsys.readouterr().out
    assert "deployment pick" in out
    deploy = tmp_path / "leagues" / "cli-best" / "deploy"  # in the league's own folder
    assert (deploy / "runner.pt").exists() and (deploy / "chaser.pt").exists() and (deploy / "pick.txt").exists()


@pytest.mark.parametrize("look", ["--status", "--report", "--best"])
def test_a_look_at_a_league_that_hasnt_started_says_so_and_creates_nothing(tmp_path, monkeypatch, capsys, look):
    monkeypatch.setattr(paths, "LEAGUES", tmp_path / "leagues")
    main(["--name", "waiting", look])  # a look needs no base
    assert capsys.readouterr().out.splitlines() == ["league waiting hasn't started: no records yet"]
    assert not (tmp_path / "leagues" / "waiting").exists()  # no empty league left behind


def test_a_league_runs_until_it_has_its_generations(tmp_path):
    lg = newLeague(tmp_path, score=networkVsBots)
    lg.run(generations=2)
    assert cli.remaining(lg.registry, 3) == 1  # a resumed league runs only what it lacks
    assert cli.remaining(lg.registry, 2) is None  # done: nothing to run
    assert cli.remaining(lg.registry, 0) == 0  # no length: forever


def test_every_generation_leaves_the_pick_and_the_report_for_a_person_to_look_at(tmp_path):
    lg = newLeague(tmp_path, score=networkVsBots, progressPlots=True)
    lg.run(generations=1)
    pick = (lg.config.deployFolder / "pick.txt").read_text()
    assert all(f"{side.value}: " in pick for side in GAME.sides)
    summary = (lg.config.reportFolder / "summary.txt").read_text()
    assert summary.startswith("after 1 generations") and "verdict:" in summary
    assert (lg.config.reportFolder / "payoff.png").exists()
