"""The league's command line (train/league/__main__.py)."""

import pytest

from packages.train.tests.league.helpers import GAME, networkVsBots, newLeague
from whitechapel.agents.networks import NetworkSpec
from whitechapel.toy.toy import GAME_OPTION
from whitechapel.toy.toy_rewards import ToyRewards
from whitechapel.toy.toy_side import ToySide
from whitechapel.train import paths
from whitechapel.train.auxiliary_config import AuxiliaryConfig
from whitechapel.train.curriculum.curriculum import Curriculum
from whitechapel.train.curriculum.warm_up_side import WarmUpSide
from whitechapel.train.imitate_config import ImitateConfig
from whitechapel.train.league import __main__ as cli
from whitechapel.train.league.league_config import LeagueConfig
from whitechapel.train.league.league_side import LeagueSide
from whitechapel.train.league.models import PlayerKind
from whitechapel.train.league.registry import Registry
from whitechapel.train.league.standings import standings
from whitechapel.train.ppo_config import PPOConfig
from whitechapel.train.side_roles import SideRoles
from whitechapel.train.testing.league_cli import recordLeagueRuns, recordWarmUps


def main(argv: list[str]) -> None:
    """The league's command on the toy game."""
    cli.main([*GAME_OPTION, *argv])


def test_cli_sets_each_sides_teacher_pool_and_benchmark(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "LEAGUES", tmp_path / "leagues")
    runs = []
    monkeypatch.setattr(cli, "League", recordLeagueRuns(runs))
    roles = ["--runner-imitate-teacher", "a.pt", "--runner-imitate-max-rounds", "3"]
    roles += ["--runner-pool", "greedy", "a.pt", "--chaser-benchmark", "oracle"]
    main(["--name", "cli", "--generations", "2", *roles, "--max-networks", "5"])
    main(["--name", "plain"])
    (config, generations), (plain, forever) = runs
    runner, chaser = config.side(ToySide.runner), config.side(ToySide.chaser)
    assert runner.roles == SideRoles(pool=("greedy", "a.pt")) and generations == 2
    assert runner.imitate == ImitateConfig(teacher="a.pt", maxRounds=3) and chaser.imitate == ImitateConfig()
    assert (chaser.roles, chaser.benchmark, runner.benchmark) == (SideRoles(), "oracle", None)
    assert config.maxNetworks == 5 and config.folder == tmp_path / "leagues" / "cli"
    assert all(plain.side(side).roles == SideRoles() for side in ToySide)  # nothing unless the config says
    assert forever == 0 and plain.trainEval == 100


def test_cli_sets_each_sides_rewards_from_the_games_keys_and_its_own(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "LEAGUES", tmp_path / "leagues")
    runs = []
    monkeypatch.setattr(cli, "League", recordLeagueRuns(runs))
    file = tmp_path / "league.toml"
    file.write_text('name = "rewards"\n[rewards]\noutcome = 2.0\n[runner.rewards]\ndistance = 0.5\n')
    main(["--config", str(file), "--chaser-rewards-gamma", "0.9"])
    [(config, _)] = runs
    assert config.side(ToySide.runner).rewards == ToyRewards(outcome=2.0, runnerDistance=0.5)
    assert config.side(ToySide.chaser).rewards == ToyRewards(outcome=2.0, gammaChaser=0.9)
    with pytest.raises(ValueError, match="chaser's rewards have no distance"):
        main(["--name", "bad", "--chaser-rewards-distance", "0.5"])  # the chaser has no shaping


def test_cli_sets_the_base_networks_roles_shares_and_thresholds(tmp_path, monkeypatch):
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
            "--nash-share",
            "0.6",
            "--verification-share",
            "0",
        ]
    )
    main(["--name", "defaults"])
    main(["--name", "on", "--no-league-exploiters", "--league-exploiters"])  # the last one counts
    (config, _), (defaults, _), (on, _) = runs
    assert not config.mainExploiters and config.leagueExploiters
    assert [config.base(side) for side in ToySide] == ["seeds/runner.pt", "seeds/chaser.pt"]
    assert (config.exploitGap, config.exploiterTimeout, config.leagueResetChance) == (0.5, 3, 0.5)
    assert (config.selfPlayShare, config.nashShare, config.verificationShare) == (0.35, 0.6, 0.0)
    assert defaults.mainExploiters and defaults.leagueExploiters
    assert all(defaults.side(side).base is None for side in ToySide)
    assert (defaults.selfPlayShare, defaults.nashShare, defaults.verificationShare) == (0.35, 0.5, 0.15)
    assert (defaults.exploitGap, defaults.struggleShare, defaults.curriculumShare) == (0.4, 0.4, 0.5)
    assert (defaults.exploiterTimeout, defaults.leagueResetChance) == (2, 0.25)
    assert on.leagueExploiters


def test_cli_sets_each_sides_budgets_and_defaults_them_to_the_same(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "LEAGUES", tmp_path / "leagues")
    runs = []
    monkeypatch.setattr(cli, "League", recordLeagueRuns(runs))
    main(["--name", "chasers", "--runner-main-budget", "0", "--runner-exploiter-budget", "0"])
    main(["--name", "even"])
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
    main(["--config", str(file), "--runner-ppo-learning-rate", "1e-4"])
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
    main(["--config", str(file), "--runner-auxiliary-learning-rate", "1e-4", "--chaser-base", "seeds/chaser.pt"])
    [(config, _)] = runs
    chaser, runner = config.side(ToySide.chaser), config.side(ToySide.runner)
    assert chaser.auxiliary == AuxiliaryConfig(passes=1, cloneWeight=0.5)
    assert runner.auxiliary == AuxiliaryConfig(learningRate=1e-4)
    assert (chaser.heads, runner.heads) == (True, None)  # the runner's base as it is


def test_a_budget_is_never_negative():
    with pytest.raises(ValueError, match="0 or more"):
        LeagueSide(mainBudget=-1)


def test_cli_makes_the_curriculums_warm_up_and_takes_its_networks_as_the_base_networks(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "LEAGUES", tmp_path / "leagues")
    monkeypatch.setattr(paths, "CURRICULA", tmp_path / "curricula")
    runs, warmUps = [], []
    monkeypatch.setattr(cli, "League", recordLeagueRuns(runs))
    monkeypatch.setattr(cli, "warmUp", recordWarmUps(warmUps))
    main(
        ["--name", "warm", "--curriculum", "warmup1", "--chaser-imitate-teacher", "a.pt", "--chaser-actor-layers", "3"]
    )
    ((config, _),) = runs
    assert (
        config.base(ToySide.runner)
        == str(Curriculum.resultOf("warmup1", ToySide.runner))
        == str(tmp_path / "curricula" / "warmup1" / "runner.pt")
    )
    assert config.base(ToySide.chaser) == str(tmp_path / "curricula" / "warmup1" / "chaser.pt")
    networks = {
        ToySide.runner: WarmUpSide(NetworkSpec(), rewards=ToyRewards()),
        ToySide.chaser: WarmUpSide(NetworkSpec.of(layers=3), ImitateConfig(teacher="a.pt"), rewards=ToyRewards()),
    }
    assert warmUps == [("warmup1", networks, config.pools, 0)]  # the warm-up before the league, with the pools
    with pytest.raises(SystemExit):  # a warm-up with nothing to make
        main(["--name", "warm", "--curriculum", "warmup1", "--runner-base", "r.pt", "--chaser-base", "c.pt"])


def test_a_side_that_names_its_base_network_is_left_out_of_the_warm_up(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "LEAGUES", tmp_path / "leagues")
    monkeypatch.setattr(paths, "CURRICULA", tmp_path / "curricula")
    runs, warmUps = [], []
    monkeypatch.setattr(cli, "League", recordLeagueRuns(runs))
    monkeypatch.setattr(cli, "warmUp", recordWarmUps(warmUps))
    main(
        [
            "--name",
            "half",
            "--curriculum",
            "warm2",
            "--runner-base",
            "earlier/runner.pt",
            "--chaser-imitate-teacher",
            "x",
        ]
    )
    ((config, _),) = runs
    assert config.base(ToySide.runner) == "earlier/runner.pt"  # an earlier league's pick, as it is
    assert config.base(ToySide.chaser) == str(tmp_path / "curricula" / "warm2" / "chaser.pt")
    assert [list(networks) for _, networks, _, _ in warmUps] == [[ToySide.chaser]]  # only the chaser warms up


def test_cli_makes_only_the_warm_up_when_asked(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "LEAGUES", tmp_path / "leagues")
    monkeypatch.setattr(paths, "CURRICULA", tmp_path / "curricula")
    runs, warmUps = [], []
    monkeypatch.setattr(cli, "League", recordLeagueRuns(runs))
    monkeypatch.setattr(cli, "warmUp", recordWarmUps(warmUps))
    main(["--name", "warm", "--curriculum", "warmup1", "--runner-actor-hidden", "32", "--warm-up"])
    [(name, networks, _, _)] = warmUps
    assert name == "warmup1" and networks[ToySide.runner] == WarmUpSide(NetworkSpec.of(hidden=32), rewards=ToyRewards())
    assert not runs and not (tmp_path / "leagues" / "warm").exists()
    assert (tmp_path / "curricula" / "warmup1" / "warm-up.log").exists()  # a warm-up alone keeps its log
    with pytest.raises(SystemExit):
        main(["--name", "warm", "--warm-up"])  # no warm-up named


def test_cli_status_prints_the_standings(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(paths, "LEAGUES", tmp_path / "leagues")
    r = Registry(paths.registryPath(tmp_path / "leagues" / "shown"))
    r.population.add(ToySide.runner, PlayerKind.bot, "greedy")
    r.population.add(ToySide.chaser, PlayerKind.network, "run-1", path="run-1/best.pt")
    main(["--name", "shown", "--status"])
    printed = capsys.readouterr().out
    assert printed == standings(r, GAME.sides) + "\n"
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
def test_a_look_at_a_league_that_hasnt_started_shows_its_warm_up_and_creates_nothing(
    tmp_path, monkeypatch, capsys, look
):
    monkeypatch.setattr(paths, "LEAGUES", tmp_path / "leagues")
    monkeypatch.setattr(paths, "CURRICULA", tmp_path / "curricula")
    warm = tmp_path / "curricula" / "warmup1"
    warm.mkdir(parents=True)
    (warm / "runner.pt").write_bytes(b"")  # the runner's copy is made; the chaser's isn't yet
    (warm / "runner.txt").write_text("imitate-greedy: PASSED, 40% against greedy, random\n")
    main(["--name", "waiting", look])
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("league waiting hasn't started")
    assert lines[1:] == [
        "warm-up warmup1:",
        "  runner: done",
        "    imitate-greedy: PASSED, 40% against greedy, random",
        "  chaser: not yet",
    ]
    assert not (tmp_path / "leagues" / "waiting").exists()  # no empty league left behind


def test_a_look_without_any_warm_up_says_so(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(paths, "LEAGUES", tmp_path / "leagues")
    monkeypatch.setattr(paths, "CURRICULA", tmp_path / "curricula")
    main(["--name", "none", "--status"])
    assert capsys.readouterr().out.splitlines()[1:] == ["no warm-ups on this machine"]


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


def test_the_warm_up_gets_each_sides_auxiliary_settings_and_heads(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "CURRICULA", tmp_path / "curricula")
    warmUps = []
    monkeypatch.setattr(cli, "warmUp", recordWarmUps(warmUps))
    heads = ["--chaser-actor-net", "gnn", "--chaser-actor-auxiliary", "--chaser-auxiliary-weight", "0.5"]
    main(["--name", "warm", "--curriculum", "warmup1", *heads, "--warm-up"])
    [(_, networks, _, _)] = warmUps
    chaser = networks[ToySide.chaser]
    assert chaser.network.shape.auxiliary and chaser.auxiliary.weight == 0.5
    assert not networks[ToySide.runner].network.shape.auxiliary  # the runner keeps its plain network
