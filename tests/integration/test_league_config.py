"""The repository's league config (packages/train/config/league.toml): the league
command reads it as it is, on the game it names (Whitechapel)."""

from pathlib import Path

from whitechapel.env.rl.reward_config import RewardConfig
from whitechapel.env.rl.side import Side
from whitechapel.train import paths
from whitechapel.train.auxiliary_config import AuxiliaryConfig
from whitechapel.train.imitate_config import ImitateConfig
from whitechapel.train.league import __main__ as cli
from whitechapel.train.ppo_config import PPOConfig
from whitechapel.train.testing.league_cli import recordLeagueRuns, recordWarmUps


def test_the_repos_league_config_runs_its_league_and_the_league_keeps_a_copy(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "LEAGUES", tmp_path / "leagues")
    runs, warmUps = [], []
    monkeypatch.setattr(cli, "League", recordLeagueRuns(runs))
    monkeypatch.setattr(cli, "warmUp", recordWarmUps(warmUps))
    file = Path(__file__).resolve().parents[2] / "packages" / "train" / "config" / "league.toml"
    cli.main(["--config", str(file), "--generations", "1"])  # the file names the game, as in make league
    ((config, generations),) = runs
    assert generations == 1 and not warmUps  # every side names its base: nothing to warm up
    # fast5: both sides go on from fast4's picks; the police's network also learns where Jack is
    jack, police = config.side(Side.jack), config.side(Side.police)
    assert config.name == "fast5"
    assert jack.base == "training/leagues/fast4/deploy/jack.pt"
    assert police.base == "training/leagues/fast4/deploy/police.pt"
    assert (jack.heads, police.heads) == (None, True)  # the police's base takes auxiliary heads, Jack's is as it is
    assert jack.roles.pool == (
        "evasive",
        "training/leagues/fast1/deploy/jack.pt",
        "training/leagues/fast3/deploy/jack.pt",
        jack.base,
    )
    assert police.roles.pool == ("heuristic", "random", "training/leagues/fast3/deploy/police.pt", police.base)
    assert (jack.benchmark, police.benchmark) == (None, "cheater")
    assert (config.parallelRuns, config.envs) == (1, 5)  # one 128-wide run at a time fits srv
    budgets = {side: (config.side(side).mainBudget, config.side(side).exploiterBudget) for side in Side}
    assert budgets == {Side.jack: (150_000, 100_000), Side.police: (900_000, 300_000)}
    # the police's long games get PPO settings of their own; Jack keeps PPO's defaults
    ppo = police.ppo
    assert (ppo.collectSteps, ppo.buffer, ppo.gaeLambda, ppo.learningRate) == (32768, 32768, 1.0, 1e-4)
    assert jack.ppo == PPOConfig()
    assert police.auxiliary == jack.auxiliary == AuxiliaryConfig()  # the step's decided defaults
    # the rewards the league trained with so far, the game's: on the new keys, nothing set
    assert police.rewards == jack.rewards == RewardConfig()
    assert police.imitate == jack.imitate == ImitateConfig()  # nothing to warm up: both sides have a base
    folder = tmp_path / "leagues" / config.name
    assert (folder / "league.toml").read_text() == file.read_text()
    assert (folder / "league.log").exists()
