"""The opponents a league learner trains against, as weights by player id."""

from thoth.train.league.league_config import LeagueConfig

MIN_WEIGHT = 1e-6  # a weight at or below this leaves a player out of a mix
HARD_POWER = 2  # a main's PFSP weighting, AlphaStar's f_hard(x) = (1 − x)²: the opponents it loses to most
LINEAR_CAP = 0.5  # a league exploiter's, AlphaStar's min(0.5, 1 − x): every opponent it doesn't beat, alike


def inMix(weight: float) -> bool:
    """Whether a player of this weight is part of a mix: the one rule everywhere."""
    return weight > MIN_WEIGHT


def mainMix(
    selfPlay: int | None, pfsp: dict[int, float], verification: dict[int, float], config: LeagueConfig
) -> dict[int, float]:
    """A main's opponents, by AlphaStar's shares: the other side's current main
    (`selfPlay`, its id), the other side's players by how hard each is for the
    main (`pfsp`, weights by id: hardWeights) and the players it does worse
    against than against the mix (`verification`, weights by id). With nobody
    to verify against, that share goes to self-play, as in AlphaStar; a group
    still empty (no main yet) gives its share to the others."""
    verificationShare, selfPlayShare = config.verificationShare, config.selfPlayShare
    if not _mass(verification):
        verificationShare, selfPlayShare = 0.0, selfPlayShare + verificationShare
    return blend(
        [
            (selfPlayShare, {selfPlay: 1.0} if selfPlay is not None else {}),
            (config.pfspShare, pfsp),
            (verificationShare, verification),
        ]
    )


def verificationWeights(mean: float, rates: dict[int, float]) -> dict[int, float]:
    """The main's verification opponents: those it wins against less often than
    on average against the other side's players (`rates[id]` below its
    `mean`), weighted by how much less. AlphaStar's "forgotten players it can
    no longer beat", measured by the main's own standard, so that it holds in a
    lopsided game too."""
    return {playerId: mean - rate for playerId, rate in rates.items() if rate < mean}


def hardWeights(rates: dict[int, float]) -> dict[int, float]:
    """A main's prioritized fictitious self-play (AlphaStar's PFSP): each opponent
    weighted (1 − x)² by the main's win rate x against it, so it trains most
    against those it loses to and not at all against those it always beats;
    evenly when it beats them all. The weights add up to 1."""
    return _shares(rates, {playerId: (1.0 - rate) ** HARD_POWER for playerId, rate in rates.items()})


def cappedWeights(rates: dict[int, float]) -> dict[int, float]:
    """A league exploiter's PFSP: each opponent weighted min(0.5, 1 − x) by its win
    rate x against it, every one it doesn't mostly beat alike, so it looks for
    weak spots across the whole league; evenly when it beats them all. The
    weights add up to 1."""
    return _shares(rates, {playerId: min(LINEAR_CAP, 1.0 - rate) for playerId, rate in rates.items()})


def curriculumWeights(rates: dict[int, float]) -> dict[int, float]:
    """A struggling main exploiter's past mains, weighted x(1 − x) by its win rate
    x against each (AlphaStar's f_var: those it beats about half the time teach
    the most); evenly when it beats none of them at all."""
    weights = {playerId: rate * (1.0 - rate) for playerId, rate in rates.items()}
    return weights if _mass(weights) else dict.fromkeys(rates, 1.0)


def exploiterMix(target: int, curriculum: dict[int, float], share: float) -> dict[int, float]:
    """A main exploiter's opponents: the target main, and `share` of the games
    over its curriculum (weights by id) when it has one."""
    if not _mass(curriculum):
        return {target: 1.0}
    return blend([(1.0 - share, {target: 1.0}), (share, curriculum)])


def blend(groups: list[tuple[float, dict[int, float]]]) -> dict[int, float]:
    """Weights by player id from (share, weights) groups: each group's weights
    scaled to its share; an empty group's share goes to the others."""
    weights: dict[int, float] = {}
    total = 0.0
    for share, members in groups:
        mass = _mass(members)
        if share <= 0 or mass <= 0:
            continue
        for playerId, w in members.items():
            weights[playerId] = weights.get(playerId, 0.0) + share * w / mass
        total += share
    if total == 0:
        raise ValueError("an opponent mix needs a positive share with somebody in it")
    return {playerId: w / total for playerId, w in weights.items()}


def _shares(rates: dict[int, float], weights: dict[int, float]) -> dict[int, float]:
    """The weights as shares of their total, every opponent alike when none has
    any (as AlphaStar's PFSP)."""
    if not _mass(weights):
        return dict.fromkeys(rates, 1.0 / len(rates))
    return blend([(1.0, weights)])


def _mass(weights: dict[int, float]) -> float:
    return sum(w for w in weights.values() if w > 0)
