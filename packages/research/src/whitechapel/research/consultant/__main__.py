"""The consultant's queries, as the agents run them:

    uv run --all-packages python -m whitechapel.research.consultant <query> [--config ...]

Queries: standings, summary, runs, warmup, ledger, probes."""

import argparse

from whitechapel.core.config_arguments import parseWithConfig
from whitechapel.core.config_options import addOptions, optionsOf
from whitechapel.research.consultant.league_consultant import LeagueConsultant
from whitechapel.research.research_config import ResearchConfig
from whitechapel.research.study_game import gameOf


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("query", help="standings, summary, runs, warmup, ledger or probes")
    addOptions(p, ResearchConfig)
    args = parseWithConfig(p, argv)
    config = ResearchConfig(**optionsOf(ResearchConfig, args))
    print(LeagueConsultant(config, gameOf(config)).ask(args.query))


if __name__ == "__main__":
    main()
