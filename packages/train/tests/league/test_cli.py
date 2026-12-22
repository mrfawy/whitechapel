"""The league's command line (train/league/__main__.py)."""

import pytest

from packages.train.tests.league.helpers import GAME, POPULATIONS, networkVsBots, newLeague
from whitechapel.agents.networks import NetworkSpec
from whitechapel.core.population import populationsOf
from whitechapel.toy.toy import CHASERS, GAME_OPTION, RUNNERS
from whitechapel.train import paths
from whitechapel.train.curriculum.curriculum import Curriculum
from whitechapel.train.league import __main__ as cli
from whitechapel.train.league.league_config import LeagueConfig
from whitechapel.train.league.league_population import LeaguePopulation
from whitechapel.train.league.models import PlayerKind
from whitechapel.train.league.registry import Registry
from whitechapel.train.league.standings import standings
from whitechapel.train.population_roles import PopulationRoles
from whitechapel.train.ppo_config import PPOConfig
from whitechapel.train.testing.league_cli import recordLeagueRuns, recordWarmUps


def main(argv: list[str]) -> None:
    """The league's command on the toy game."""
    cli.main([*GAME_OPTION, *argv])


def test_cli_sets_each_populations_teacher_pool_and_benchmark(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "LEAGUES", tmp_path / "leagues")
    runs = []
    monkeypatch.setattr(cli, "League", recordLeagueRuns(runs))
    roles = [
        *("--player-runner-teacher", "a.pt", "--player-runner-pool", "greedy", "a.pt"),
        *("--player-chaser-benchmark", "oracle"),
    ]
    main(["--name", "cli", "--generations", "2", *roles, "--max-networks", "5"])
    main(["--name", "plain"])
    (config, generations), (plain, forever) = runs
    runner, chaser = config.of(RUNNERS), config.of(CHASERS)
    assert runner.roles == PopulationRoles(teacher="a.pt", pool=("greedy", "a.pt")) and generations == 2
    assert (chaser.roles, chaser.benchmark, runner.benchmark) == (PopulationRoles(), "oracle", None)
    assert config.maxNetworks == 5 and config.folder == tmp_path / "leagues" / "cli"
    assert all(plain.of(players).roles == PopulationRoles() for players in POPULATIONS)  # nothing unless set
    assert forever == 0 and (plain.cellBatch, plain.poolCap) == (10, 400)  # the defaults


def test_cli_sets_the_base_networks_roles_shares_and_thresholds(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "LEAGUES", tmp_path / "leagues")
    runs = []
    monkeypatch.setattr(cli, "League", recordLeagueRuns(runs))
    main(
        [
            "--name",
            "roles",
            "--no-main-exploiters",
            "--player-runner-base",
            "seeds/runner.pt",
            "--player-chaser-base",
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
    assert [config.base(players) for players in POPULATIONS] == ["seeds/runner.pt", "seeds/chaser.pt"]
    assert (config.exploitGap, config.exploiterTimeout, config.leagueResetChance) == (0.5, 3, 0.5)
    assert (config.selfPlayShare, config.nashShare, config.verificationShare) == (0.35, 0.6, 0.0)
    assert defaults.mainExploiters and defaults.leagueExploiters
    assert all(defaults.of(players).base is None for players in POPULATIONS)
    assert (defaults.selfPlayShare, defaults.nashShare, defaults.verificationShare) == (0.35, 0.5, 0.15)
    assert (defaults.exploitGap, defaults.struggleShare, defaults.curriculumShare) == (0.4, 0.4, 0.5)
    assert (defaults.exploiterTimeout, defaults.leagueResetChance) == (2, 0.25)
    assert on.leagueExploiters


def test_cli_sets_each_populations_budgets_and_defaults_them_to_the_same(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "LEAGUES", tmp_path / "leagues")
    runs = []
    monkeypatch.setattr(cli, "League", recordLeagueRuns(runs))
    main(["--name", "chasers", "--player-runner-main-budget", "0", "--player-runner-exploiter-budget", "0"])
    main(["--name", "even"])
    (chasers, _), (even, _) = runs

    def budgetsOf(config: LeagueConfig) -> list[tuple[int, int]]:
        return [(config.of(players).mainBudget, config.of(players).exploiterBudget) for players in POPULATIONS]

    assert budgetsOf(chasers) == [(0, 0), (150_000, 50_000)]
    assert budgetsOf(even) == [(150_000, 50_000)] * 2


def test_cli_sets_each_populations_ppo_settings_from_a_config_files_population_table(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "LEAGUES", tmp_path / "leagues")
    runs = []
    monkeypatch.setattr(cli, "League", recordLeagueRuns(runs))
    file = tmp_path / "league.toml"
    table = "[player.chaser.ppo]\ngae-lambda = 0.99\ncollect-steps = 16384\nbuffer = 16384\n"
    file.write_text(f'name = "populations"\n{table}')
    main(["--config", str(file), "--player-runner-ppo-learning-rate", "1e-4"])
    [(config, _)] = runs
    assert config.of(CHASERS).ppo == PPOConfig(gaeLambda=0.99, collectSteps=16384, buffer=16384)
    assert config.of(RUNNERS).ppo == PPOConfig(learningRate=1e-4)


def test_a_budget_is_never_negative():
    with pytest.raises(ValueError, match="0 or more"):
        LeaguePopulation(mainBudget=-1)


def test_cli_makes_the_curriculums_warm_up_and_takes_its_networks_as_the_base_networks(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "LEAGUES", tmp_path / "leagues")
    monkeypatch.setattr(paths, "CURRICULA", tmp_path / "curricula")
    runs, warmUps = [], []
    monkeypatch.setattr(cli, "League", recordLeagueRuns(runs))
    monkeypatch.setattr(cli, "warmUp", recordWarmUps(warmUps))
    teacher = ["--player-chaser-teacher", "a.pt", "--player-chaser-actor-layers", "3"]
    main(["--name", "warm", "--curriculum", "warmup1", *teacher])
    ((config, _),) = runs
    assert (
        config.base(RUNNERS)
        == str(Curriculum.resultOf("warmup1", RUNNERS))
        == str(tmp_path / "curricula" / "warmup1" / "player.runner.pt")
    )
    assert config.base(CHASERS) == str(tmp_path / "curricula" / "warmup1" / "player.chaser.pt")
    networks = {RUNNERS: NetworkSpec(), CHASERS: NetworkSpec.of(layers=3)}
    assert warmUps == [("warmup1", networks, config.roles, 0)]  # the warm-up before the league, with its roles
    assert config.of(CHASERS).roles.teacher == "a.pt"
    bases = ["--player-runner-base", "r.pt", "--player-chaser-base", "c.pt"]
    with pytest.raises(SystemExit):  # a warm-up with nothing to make
        main(["--name", "warm", "--curriculum", "warmup1", *bases])


def test_a_population_that_names_its_base_network_is_left_out_of_the_warm_up(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "LEAGUES", tmp_path / "leagues")
    monkeypatch.setattr(paths, "CURRICULA", tmp_path / "curricula")
    runs, warmUps = [], []
    monkeypatch.setattr(cli, "League", recordLeagueRuns(runs))
    monkeypatch.setattr(cli, "warmUp", recordWarmUps(warmUps))
    roles = ["--player-runner-base", "earlier/runner.pt", "--player-chaser-teacher", "oracle"]
    main(["--name", "half", "--curriculum", "warm2", *roles])
    ((config, _),) = runs
    assert config.base(RUNNERS) == "earlier/runner.pt"  # an earlier league's pick, as it is
    assert config.base(CHASERS) == str(tmp_path / "curricula" / "warm2" / "player.chaser.pt")
    assert [list(networks) for _, networks, _, _ in warmUps] == [[CHASERS]]  # only the chasers warm up


def test_cli_makes_only_the_warm_up_when_asked(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "LEAGUES", tmp_path / "leagues")
    monkeypatch.setattr(paths, "CURRICULA", tmp_path / "curricula")
    runs, warmUps = [], []
    monkeypatch.setattr(cli, "League", recordLeagueRuns(runs))
    monkeypatch.setattr(cli, "warmUp", recordWarmUps(warmUps))
    main(["--name", "warm", "--curriculum", "warmup1", "--player-runner-actor-hidden", "32", "--warm-up"])
    [(name, networks, _, _)] = warmUps
    assert name == "warmup1" and networks[RUNNERS] == NetworkSpec.of(hidden=32)
    assert not runs and not (tmp_path / "leagues" / "warm").exists()
    assert (tmp_path / "curricula" / "warmup1" / "warm-up.log").exists()  # a warm-up alone keeps its log
    with pytest.raises(SystemExit):
        main(["--name", "warm", "--warm-up"])  # no warm-up named


def test_cli_status_prints_the_standings(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(paths, "LEAGUES", tmp_path / "leagues")
    r = Registry(paths.registryPath(tmp_path / "leagues" / "shown"))
    r.players.add(RUNNERS, PlayerKind.bot, "greedy")
    r.players.add(CHASERS, PlayerKind.network, "run-1", path="run-1/best.pt")
    main(["--name", "shown", "--status"])
    printed = capsys.readouterr().out
    assert printed == standings(r, populationsOf(GAME)) + "\n"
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
    assert all((deploy / name).exists() for name in ("player.runner.pt", "player.chaser.pt", "pick.txt"))


@pytest.mark.parametrize("look", ["--status", "--report", "--best"])
def test_a_look_at_a_league_that_hasnt_started_shows_its_warm_up_and_creates_nothing(
    tmp_path, monkeypatch, capsys, look
):
    monkeypatch.setattr(paths, "LEAGUES", tmp_path / "leagues")
    monkeypatch.setattr(paths, "CURRICULA", tmp_path / "curricula")
    warm = tmp_path / "curricula" / "warmup1"
    warm.mkdir(parents=True)
    (warm / "player.runner.pt").write_bytes(b"")  # the runners' copy is made; the chasers' isn't yet
    (warm / "player.runner.txt").write_text("imitate-greedy: PASSED, 40% against greedy, random\n")
    main(["--name", "waiting", look])
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("league waiting hasn't started")
    assert lines[1:] == [
        "warm-up warmup1:",
        "  player.runner: done",
        "    imitate-greedy: PASSED, 40% against greedy, random",
        "  player.chaser: not yet",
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
    assert all(f"{players.name}: " in pick for players in POPULATIONS)
    summary = (lg.config.reportFolder / "summary.txt").read_text()
    assert summary.startswith("after 1 generations") and "verdict:" in summary
    assert (lg.config.reportFolder / "payoff.png").exists()
