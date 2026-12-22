"""The repository's league config (packages/train/config/league.toml): the league
command reads it as it is, on the game it names (Whitechapel)."""

from pathlib import Path

from whitechapel.core.population import populationOf
from whitechapel.env.rl.side import Side
from whitechapel.env.rl.whitechapel_game import WhitechapelGame
from whitechapel.train import paths
from whitechapel.train.league import __main__ as cli
from whitechapel.train.ppo_config import PPOConfig
from whitechapel.train.testing.league_cli import recordLeagueRuns, recordWarmUps

GAME = WhitechapelGame()
JACKS, POLICE = populationOf(GAME, Side.jack), populationOf(GAME, Side.police)


def test_the_repos_league_config_runs_its_league_and_the_league_keeps_a_copy(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "LEAGUES", tmp_path / "leagues")
    runs, warmUps = [], []
    monkeypatch.setattr(cli, "League", recordLeagueRuns(runs))
    monkeypatch.setattr(cli, "warmUp", recordWarmUps(warmUps))
    file = Path(__file__).resolve().parents[2] / "packages" / "train" / "config" / "league.toml"
    cli.main(["--config", str(file), "--generations", "1"])  # the file names the game, as in make league
    ((config, generations),) = runs
    assert generations == 1 and warmUps == []  # fast5 starts from fast4's picks: no warm-up
    jack, police = config.of(JACKS), config.of(POLICE)
    assert (config.name, jack.base, police.base) == (
        "fast5", "training/leagues/fast4/deploy/jack.pt", "training/leagues/fast4/deploy/police.pt"
    )  # fmt: skip
    earlier = [f"training/leagues/{league}/deploy/jack.pt" for league in ("fast1", "fast3", "fast4")]
    assert jack.roles.pool == ("evasive", *earlier)
    fast = [f"training/leagues/{league}/deploy/police.pt" for league in ("fast3", "fast4")]
    assert police.roles.pool == ("heuristic", "random", *fast)
    assert (jack.benchmark, police.benchmark) == (None, "cheater")
    assert (config.parallelRuns, config.envs, config.trainEval) == (1, 5, 400)  # one 128-wide run at a time fits srv
    budgets = {
        players: (config.of(players).mainBudget, config.of(players).exploiterBudget) for players in (JACKS, POLICE)
    }
    assert budgets == {JACKS: (150_000, 100_000), POLICE: (900_000, 300_000)}
    # the police's long games get PPO settings of their own; Jack keeps PPO's defaults
    ppo = police.ppo
    assert (ppo.collectSteps, ppo.buffer, ppo.gaeLambda, ppo.learningRate) == (32768, 32768, 1.0, 1e-4)
    assert jack.ppo == PPOConfig()
    folder = tmp_path / "leagues" / config.name
    assert (folder / "league.toml").read_text() == file.read_text()
    assert (folder / "league.log").exists()
