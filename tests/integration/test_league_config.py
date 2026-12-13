"""The repository's league config (packages/train/config/league.toml): the league
command reads it as it is, on the game it names (Whitechapel)."""

from pathlib import Path

from whitechapel.env.rl.side import Side
from whitechapel.train import paths
from whitechapel.train.league import __main__ as cli
from whitechapel.train.testing.league_cli import recordLeagueRuns, recordWarmUps


def test_the_repos_league_config_runs_its_league_and_the_league_keeps_a_copy(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "LEAGUES", tmp_path / "leagues")
    runs, warmUps = [], []
    monkeypatch.setattr(cli, "League", recordLeagueRuns(runs))
    monkeypatch.setattr(cli, "warmUp", recordWarmUps(warmUps))
    file = Path(__file__).resolve().parents[2] / "packages" / "train" / "config" / "league.toml"
    cli.main(["--config", str(file), "--generations", "1"])  # the file names the game, as in make league
    ((config, generations),) = runs
    [(curriculum, networks, roles, _)] = warmUps
    assert generations == 1 and curriculum and roles == config.roles
    # fast1's picks teach and join the bots in the pools; the police are measured against the cheater
    jack, police = config.side(Side.jack).roles, config.side(Side.police).roles
    assert (jack.teacher, police.teacher) == tuple(f"training/leagues/fast1/deploy/{s}.pt" for s in ("jack", "police"))
    assert jack.pool == ("evasive", "random", "shortest_path", "wander", jack.teacher)
    assert police.pool == ("heuristic", "random", police.teacher)
    assert (config.side(Side.jack).benchmark, config.side(Side.police).benchmark) == (None, "cheater")
    assert (config.parallelRuns, config.envs) == (1, 5)  # one 128-wide run at a time fits srv
    # only the police trains: Jack's budgets are 0, so its weights never change
    budgets = {side: (config.side(side).mainBudget, config.side(side).exploiterBudget) for side in Side}
    assert budgets == {Side.jack: (0, 0), Side.police: (450_000, 100_000)}
    assert set(networks) == set(Side)
    # twice the network arch-3 chose, for the actor and the critic of both sides
    assert {network.name for network in networks.values()} == {"gnn2x128h128"}
    folder = tmp_path / "leagues" / config.name
    assert (folder / "league.toml").read_text() == file.read_text()
    assert (folder / "league.log").exists()
