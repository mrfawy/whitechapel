from dataclasses import dataclass

import numpy as np

from rl.side import Side
from training.league import nash
from training.league.equilibrium import Equilibrium
from training.league.models import Match, Player


@dataclass
class MetaGame:
    """The table of results between the two populations: `wins[j, p]` is the
    share of games Jack `jacks[j]` won against police `police[p]`, over all
    their matches (PSRO's empirical meta-game, doc/rl-review.md R6.3)."""

    jacks: list[Player]
    police: list[Player]
    wins: np.ndarray

    @staticmethod
    def isComplete(jacks: list[Player], police: list[Player], matches: list[Match]) -> bool:
        """Whether every pair of these players has played (a table can be made)."""
        played = {(m.jackId, m.policeId) for m in matches if m.games}
        return all((jack.id, cop.id) in played for jack in jacks for cop in police)

    @classmethod
    def of(cls, jacks: list[Player], police: list[Player], matches: list[Match]) -> "MetaGame":
        """The table for these players; every pair must have played (isComplete)."""
        played: dict[tuple[int, int], list[int]] = {}
        for m in matches:
            games, won = played.get((m.jackId, m.policeId), [0, 0])
            played[(m.jackId, m.policeId)] = [games + m.games, won + m.jackWins]
        wins = np.zeros((len(jacks), len(police)))
        for j, jack in enumerate(jacks):
            for p, cop in enumerate(police):
                games, won = played.get((jack.id, cop.id), [0, 0])
                if games == 0:
                    raise ValueError(f"{jack.name} and {cop.name} haven't played")
                wins[j, p] = won / games
        return cls(jacks, police, wins)

    def solve(self) -> Equilibrium:
        jackMix, policeMix, value = nash.solve(self.wins)
        jackRatings = self.wins @ policeMix  # each Jack's win rate against the police mix
        policeRatings = 1.0 - jackMix @ self.wins  # each police player's win rate against Jack's mix
        return Equilibrium(
            weights={Side.jack: self._byId(self.jacks, jackMix), Side.police: self._byId(self.police, policeMix)},
            ratings={
                Side.jack: self._byId(self.jacks, jackRatings),
                Side.police: self._byId(self.police, policeRatings),
            },
            value=value,
        )

    def winRate(self, player: Player, opponent: Player) -> float:
        """`player`'s share of the games won against `opponent`, whichever side it plays."""
        if player.side == Side.jack:
            return float(self.wins[self._index(self.jacks, player), self._index(self.police, opponent)])
        return 1.0 - float(self.wins[self._index(self.jacks, opponent), self._index(self.police, player)])

    def payoff(self, player: Player, mix: dict[int, float]) -> float:
        """`player`'s win rate against the other side's members of `mix` (weights
        by player id), each counted by its share."""
        opponents = [o for o in (self.police if player.side == Side.jack else self.jacks) if mix.get(o.id, 0.0) > 0]
        total = sum(mix[o.id] for o in opponents)
        return sum(mix[o.id] * self.winRate(player, o) for o in opponents) / total

    def gain(self, player: Player, mix: dict[int, float]) -> float:
        """How much more `player` wins against the other side's part of `mix`
        than its own side's part does. For a new best response to a Nash mix,
        PSRO's estimate of how exploitable that mix was: about 0 once the
        league has converged, and never more than a true best response gains."""
        own = [p for p in (self.jacks if player.side == Side.jack else self.police) if mix.get(p.id, 0.0) > 0]
        value = sum(mix[p.id] * self.payoff(p, mix) for p in own) / sum(mix[p.id] for p in own)
        return self.payoff(player, mix) - value

    def worstCase(self, player: Player) -> float:
        """`player`'s lowest win rate against any member of the other side."""
        opponents = self.police if player.side == Side.jack else self.jacks
        return min(self.winRate(player, o) for o in opponents)

    @staticmethod
    def _index(players: list[Player], player: Player) -> int:
        return next(i for i, p in enumerate(players) if p.id == player.id)

    @staticmethod
    def _byId(players: list[Player], values: np.ndarray) -> dict[int, float]:
        return {p.id: float(v) for p, v in zip(players, values, strict=False)}
