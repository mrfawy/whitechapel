"""Police beliefs about Jack, computed only from public information.

Replaces the old NavTracker heuristic (doc/rl-review.md, items B4 and B7). `navGraph()`
gives the UI the same kind of nav graph NavTracker used to, built from the particles.

Location belief: a particle filter. Each particle is one "imaginary Jack" for the
current night: his current spot, the spots he has visited tonight, a hideout
hypothesis drawn from the current hideout belief, and the log-likelihood of his
path under *every* possible hideout.
  - Jack moves: every particle makes a move of the same, public kind: a normal step
    (no passing a crossing held by police), an alley (another circle on a block's
    perimeter) or a coach leg (an adjacent circle, police ignored; the second leg
    can't return to where the coach started). Steps toward its hideout hypothesis
    are preferred (`goalBias`); steps that leave the hideout out of reach in the
    moves left are unlikely (`infeasibleWeight`) but possible, so an erratic Jack is
    never ruled out. A share of steps (`wanderMix`) is a uniformly random legal
    step instead: a Jack who wanders before heading home (to hide his hideout)
    would otherwise look nearly impossible, and the filter would lose him and
    reject real evidence as inconsistent.
  - Night 3's double event: two crime scenes, Jack at either, both visited.
  - Empty search at X: drop particles that have visited X so far tonight (Jack may
    still go there later).
  - Clue at X: drop particles that have not visited X so far tonight.
  - Failed arrest at X: drop particles currently on X.
  - Survivors are cloned back up to the particle count. If a filter would remove
    every particle, the night is replayed from its log with more particles; if that
    also fails, the filter is skipped and counted in `depletions`.
  The belief is the share of particles on each spot, blended with a small share
  (`supportMix`) of a uniform spread over `support`: an exact superset of Jack's
  possible spots (legal moves, empty searches and failed arrests applied, clues
  ignored). The true location is always in `support`, so it never gets probability
  0, even when no particle happened to follow Jack's actual path.

Hideout belief: starts uniform over the possible hideouts. The night ends the
moment Jack declares his escape on his hideout (after a normal move), so at night
end every particle standing on spot X is evidence for "hideout = X", importance-weighted by how
likely its path was if X were the hideout, relative to how it was sampled. Multiplied
into the previous belief, this is a soft version of intersecting the possible
end-of-night locations, night after night. A small floor share (`hideoutFloor`),
spread over spots in `support` (Jack stands on his hideout, so it is in `support`),
keeps a sampling miss from ruling out the real hideout forever.
"""

import logging
from dataclasses import dataclass
from enum import Enum
from typing import Dict, FrozenSet, List, Optional, Union

import networkx as nx
import numpy as np
from pymitter import EventEmitter

from components.graph.GraphFacade import GraphFacade
from components.graph.JackGraph import JackLocation
from components.track.MoveTracker import MoveTracker
from components.track.PoliceTracker import PoliceTracker
from events.GameEvent import NightAdvanced
from events.JackEvent import (
    ClueFound,
    EmptyFound,
    JackArrivedHideout,
    JackKilled,
    JackMoved,
    MoveKind,
)
from events.PoliceEvent import ArrestFailed



class ParticleStep(Enum):
    """One step of a particle. A coach ride is two steps with different rules."""

    NORMAL = "normal"
    ALLEY = "alley"
    COACH_FIRST = "coach_first"  # needs a second leg that doesn't come back
    COACH_SECOND = "coach_second"  # can't return to where the coach started


class EvidenceKind(Enum):
    CLUE = "clue"  # Jack has visited the spot tonight, so far
    EMPTY = "empty"  # Jack hasn't visited the spot tonight, so far
    ARREST_FAILED = "arrest_failed"  # Jack isn't on the spot now


@dataclass(frozen=True)
class MoveObs:
    """Jack made a step of this kind; the police were on these crossings."""

    step: ParticleStep
    police: FrozenSet[str]
    movesLeftAfter: int


@dataclass(frozen=True)
class Evidence:
    kind: EvidenceKind
    spot: int


Observation = Union[MoveObs, Evidence]

# The board never changes, so these are computed once per process.
_DIST: Optional[np.ndarray] = None  # spot-to-spot shortest path lengths, by spot idx


def _distances(gf: GraphFacade) -> np.ndarray:
    global _DIST
    if _DIST is None:
        g = gf.gJack
        n = len(g.idx_id)
        d = np.full((n, n), 10_000, dtype=np.int32)
        for src, lengths in nx.all_pairs_shortest_path_length(g.gJack):
            for dst, l in lengths.items():
                d[g.id_idx[src], g.id_idx[dst]] = l
        _DIST = d
    return _DIST


_ADJ: Dict[int, List[int]] = {}  # spot idx -> adjacent spot idxs (police ignored)
_ALLEY: Dict[int, List[int]] = {}  # spot idx -> alley destination idxs


def _adjacent(gf: GraphFacade, u: int) -> List[int]:
    if u not in _ADJ:
        _ADJ[u] = [v.idx for v in gf.getAdjSpots(gf.gJack.populateJackLoc(gf.gJack.idx_id[u]))]
    return _ADJ[u]


def _alley(gf: GraphFacade, u: int) -> List[int]:
    if u not in _ALLEY:
        _ALLEY[u] = [
            v.idx for v in gf.getAlleyDestinations(gf.gJack.populateJackLoc(gf.gJack.idx_id[u]))
        ]
    return _ALLEY[u]


def _logsumexp(x: np.ndarray, axis: int) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    with np.errstate(divide="ignore"):
        return np.squeeze(m, axis=axis) + np.log(np.sum(np.exp(x - m), axis=axis))


class Particles:
    """Imaginary Jacks.

    loc: (n,) current spot; visited: (n, S) spots visited tonight; hyp: (n,) hideout
    hypothesis steering the moves; ll: (n, S) log-likelihood of the path so far if
    the hideout were each spot; path: (n, moves+1) spots tonight, in order.
    """

    def __init__(self, loc, visited, hyp, ll, path):
        self.loc, self.visited, self.hyp, self.ll, self.path = loc, visited, hyp, ll, path

    def __len__(self):
        return len(self.loc)

    def take(self, idx) -> "Particles":
        return Particles(
            self.loc[idx],
            self.visited[idx],
            self.hyp[idx],
            self.ll[idx],
            self.path[idx],
        )


class BeliefTracker:
    def __init__(
        self,
        ee: EventEmitter,
        policeTracker: PoliceTracker,
        moveTracker: MoveTracker,
        gf: GraphFacade,
        numParticles: int = 2000,
        goalBias: float = 2.0,  # how purposefully Jack is assumed to head home
        infeasibleWeight: float = 0.05,
        wanderMix: float = 0.3,  # share of steps assumed uniformly random
        supportMix: float = 0.02,
        hideoutFloor: float = 0.01,
        replayFactor: int = 10,
        replayAttempts: int = 3,
        seed: Optional[int] = None,
        enabled: bool = True,
    ):
        """enabled=False: track nothing (no event listeners, no cost). For runs where
        nobody reads the belief, e.g. Jack training against belief-free bots; any
        belief query then raises instead of returning a wrong answer."""
        self.ee = ee
        self.policeTracker = policeTracker
        self.moveTracker = moveTracker
        self.gf = gf
        self.N = numParticles
        self.goalBias = goalBias
        self.infeasibleWeight = infeasibleWeight
        self.wanderMix = wanderMix
        self.supportMix = supportMix
        self.hideoutFloor = hideoutFloor
        self.replayFactor = replayFactor
        self.replayAttempts = replayAttempts
        self.rng = np.random.default_rng(seed)

        self.spots: List[JackLocation] = gf.getAllSpots()  # index == spot idx
        self.S = len(self.spots)
        self.dist = _distances(gf)

        self.hideoutBelief = np.zeros(self.S)
        for h in gf.getPossibleHideouts():
            self.hideoutBelief[h.idx] = 1.0
        self.hideoutBelief /= self.hideoutBelief.sum()

        self.depletions = 0  # filters skipped because nothing consistent was left
        self.enabled = enabled
        self.resetNight()

        if not enabled:
            return
        ee.on(NightAdvanced.id, self.onNightAdvanced)
        ee.on(JackKilled.id, self.onJackKilled)
        ee.on(JackMoved.id, self.onJackMoved)
        ee.on(ClueFound.id, self.onClueFound)
        ee.on(EmptyFound.id, self.onEmptyFound)
        ee.on(ArrestFailed.id, self.onArrestFailed)
        ee.on(JackArrivedHideout.id, self.onJackArrivedHideout)

    # ---------- public API ----------

    def _requireEnabled(self):
        if not self.enabled:
            raise RuntimeError("belief tracking is off for this game (police_belief=False)")

    def locBeliefVector(self) -> np.ndarray:
        self._requireEnabled()
        if self.p is None:
            return np.zeros(self.S)
        uniform = self.support / self.support.sum()
        particles = np.bincount(self.p.loc, minlength=self.S) / len(self.p)
        return (1 - self.supportMix) * particles + self.supportMix * uniform

    def calcBelief(self) -> Dict[JackLocation, float]:
        return {l: float(p) for l, p in zip(self.spots, self.locBeliefVector())}

    def hideoutBeliefVector(self) -> np.ndarray:
        self._requireEnabled()
        return self.hideoutBelief.copy()

    def visitedShare(self) -> np.ndarray:
        """Per spot, the share of particles that visited it tonight: how likely
        Jack has been there (e.g. where a search is most likely to find a clue)."""
        self._requireEnabled()
        if self.p is None:
            return np.zeros(self.S)
        return self.p.visited.mean(axis=0)

    def calcHideoutBelief(self) -> Dict[JackLocation, float]:
        return {l: float(p) for l, p in zip(self.spots, self.hideoutBeliefVector())}

    def navGraph(self) -> nx.DiGraph:
        self._requireEnabled()
        """Paths Jack may have taken tonight, for the UI.

        Nodes: spots on any surviving particle path, with `prob` = current location
        belief. Edges: moves those paths made, with `weight` = share of particles
        that made that move.
        """
        g = nx.DiGraph()
        if self.p is None:
            return g
        attrs = self.gf.gJack.gJack.nodes
        belief = self.locBeliefVector()
        for i in np.unique(self.p.path):
            sid = self.gf.gJack.idx_id[int(i)]
            g.add_node(sid, **attrs[sid], prob=float(belief[i]))
        if self.p.path.shape[1] > 1:
            pairs = np.stack([self.p.path[:, :-1], self.p.path[:, 1:]], axis=-1).reshape(-1, 2)
            edges, counts = np.unique(pairs, axis=0, return_counts=True)
            for (u, v), c in zip(edges, counts):
                g.add_edge(
                    self.gf.gJack.idx_id[int(u)],
                    self.gf.gJack.idx_id[int(v)],
                    weight=float(c) / len(self.p),
                )
        return g

    # ---------- event handlers ----------

    def resetNight(self):
        self.starts: List[int] = []
        self.log: List[Observation] = []  # this night's observations, for replay
        self.p: Optional[Particles] = None
        self.support = np.zeros(self.S, dtype=bool)  # superset of possible spots
        self.coachLegDone = False  # first coach leg made, second pending

    def onNightAdvanced(self, ev: NightAdvanced):
        self.resetNight()

    def onJackKilled(self, ev: JackKilled):
        if self.log:  # a kill after moves means a new night without NightAdvanced
            self.resetNight()
        self.starts.append(ev.at.idx)
        self.support[ev.at.idx] = True
        self.p = self._initParticles(self.N)

    def onJackMoved(self, ev: JackMoved):
        if self.p is None:
            return
        police = frozenset(l.id for l in self.policeTracker.getAllPoliceLocations())
        # MoveTracker advances after this handler (JackTracker emits MoveAdvanced)
        movesLeftAfter = self.moveTracker.maxMoves - self.moveTracker.currentMove - 1
        if ev.kind == MoveKind.coach:
            step = ParticleStep.COACH_SECOND if self.coachLegDone else ParticleStep.COACH_FIRST
            self.coachLegDone = not self.coachLegDone
        else:
            step = ParticleStep.ALLEY if ev.kind == MoveKind.alley else ParticleStep.NORMAL
        support = np.zeros(self.S, dtype=bool)
        for u in np.flatnonzero(self.support):
            support[self._destinations(int(u), step, police, prev=-1)] = True
        self.support = support
        self._apply(MoveObs(step, police, movesLeftAfter))

    def onClueFound(self, ev: ClueFound):
        self._apply(Evidence(EvidenceKind.CLUE, ev.at.idx))

    def onEmptyFound(self, ev: EmptyFound):
        self.support[ev.at.idx] = False  # not visited *so far*; may still go there later
        self._apply(Evidence(EvidenceKind.EMPTY, ev.at.idx))

    def onArrestFailed(self, ev: ArrestFailed):
        self.support[ev.at.idx] = False
        self._apply(Evidence(EvidenceKind.ARREST_FAILED, ev.at.idx))

    def onJackArrivedHideout(self, ev: JackArrivedHideout):
        # Public: Jack declared his escape, so he is standing on his hideout now.
        # Standing on it earlier is no evidence against it: he may have stayed
        # silent then, or got there by a special move (G6).
        if self.p is None:
            return
        p, prior = self.p, self.hideoutBelief
        with np.errstate(divide="ignore"):
            logPrior = np.log(prior)
        # log q(path): how likely each path was under the sampling mixture over hyps
        logq = _logsumexp(p.ll + logPrior[None, :], axis=1)
        w = np.exp(p.ll[np.arange(len(p)), p.loc] - logq)
        post = prior * np.bincount(p.loc, weights=w, minlength=self.S)
        floor = prior * self.support
        if post.sum() > 0 and floor.sum() > 0:
            self.hideoutBelief = (1 - self.hideoutFloor) * post / post.sum() + (
                self.hideoutFloor * floor / floor.sum()
            )
        elif floor.sum() > 0:
            self.hideoutBelief = floor / floor.sum()

    # ---------- particle machinery ----------

    def _initParticles(self, n: int) -> Particles:
        loc = self.rng.choice(np.array(self.starts, dtype=np.int64), size=n)
        visited = np.zeros((n, self.S), dtype=bool)
        visited[:, self.starts] = True  # double event: both crime scenes are on his sheet
        hyp = self.rng.choice(self.S, size=n, p=self.hideoutBelief)
        return Particles(
            loc, visited, hyp, np.zeros((n, self.S), dtype=np.float32), loc[:, None]
        )

    def _apply(self, obs: Observation):
        if self.p is None:
            return
        self.log.append(obs)
        res = self._step(self.p, obs, self.N)
        if res is None:
            res = self._replay()
        if res is None:
            self.depletions += 1
            logging.warning(f"belief: no particle consistent with {obs}, skipping it")
            return
        self.p = res

    def _step(self, p: Particles, obs: Observation, refillTo: int) -> Optional[Particles]:
        if isinstance(obs, MoveObs):
            p = self._move(p, obs.step, obs.police, obs.movesLeftAfter)
        else:
            if obs.kind == EvidenceKind.EMPTY:
                keep = ~p.visited[:, obs.spot]
            elif obs.kind == EvidenceKind.CLUE:
                keep = p.visited[:, obs.spot]
            elif obs.kind == EvidenceKind.ARREST_FAILED:
                keep = p.loc != obs.spot
            else:
                raise ValueError(obs.kind)
            if not keep.all():  # copying the arrays only when something is dropped
                p = p.take(keep)
        if len(p) == 0:
            return None
        if len(p) < refillTo:
            p = p.take(self.rng.integers(0, len(p), size=refillTo))
        return p

    def _move(
        self, p: Particles, step: ParticleStep, police: FrozenSet[str], movesLeftAfter: int
    ) -> Particles:
        newLoc = np.full(len(p), -1, dtype=np.int64)
        ll = p.ll.copy()
        # the second coach leg also depends on where the coach started
        prev = p.path[:, -2] if step == ParticleStep.COACH_SECOND else np.full(len(p), -1)
        for u, pv in np.unique(np.stack([p.loc, prev], axis=1), axis=0).tolist():
            members = np.flatnonzero((p.loc == u) & (prev == pv))
            legal = np.array(self._destinations(u, step, police, pv), dtype=np.int64)
            u = np.int64(u)
            if len(legal) == 0:
                continue  # no legal move: Jack would have lost, particle dies
            # move log-probabilities under every hideout h: (moves, S)
            d = self.dist[legal]
            logw = self.goalBias * (self.dist[u][None, :] - d)  # +1 closer, -1 further
            logw = logw + np.where(d <= movesLeftAfter, 0.0, np.log(self.infeasibleWeight))
            logp = logw - _logsumexp(logw, axis=0)[None, :]
            # sample with each particle's own hypothesis (Gumbel-max trick)
            g = self.rng.gumbel(size=(len(legal), len(members)))
            choice = np.argmax(logw[:, p.hyp[members]] + g, axis=0)
            if self.wanderMix > 0:  # sometimes a uniformly random legal step
                logp = np.logaddexp(
                    np.log1p(-self.wanderMix) + logp, np.log(self.wanderMix / len(legal))
                )
                wander = self.rng.random(len(members)) < self.wanderMix
                choice[wander] = self.rng.integers(0, len(legal), size=int(wander.sum()))
            newLoc[members] = legal[choice]
            ll[members] += logp[choice]
        alive = newLoc >= 0
        p = Particles(p.loc, p.visited, p.hyp, ll, p.path).take(alive)
        p.loc = newLoc[alive]
        p.path = np.concatenate([p.path, p.loc[:, None]], axis=1)
        rows = np.arange(len(p))
        p.visited[rows, p.loc] = True
        return p

    def _destinations(
        self, u: int, step: ParticleStep, police: FrozenSet[str], prev: int
    ) -> List[int]:
        """Where a Jack on spot u can go with this step (rulebook pp. 15, 19-20)."""
        if step == ParticleStep.NORMAL:
            return self._legalMoves(u, police)
        if step == ParticleStep.ALLEY:
            return _alley(self.gf, u)
        if step == ParticleStep.COACH_FIRST:  # needs a second leg that doesn't come back to u
            return [v for v in _adjacent(self.gf, u) if any(w != u for w in _adjacent(self.gf, v))]
        if step == ParticleStep.COACH_SECOND:
            return [v for v in _adjacent(self.gf, u) if v != prev]
        raise ValueError(step)

    def _legalMoves(self, u: int, police: FrozenSet[str]) -> List[int]:
        # legal if at least one connecting path avoids every police-held crossing
        return [
            self.gf.gJack.id_idx[v]
            for v, paths in self.gf.normalMovePaths(self.gf.gJack.idx_id[u])
            if any(not (p & police) for p in paths)
        ]

    def _replay(self) -> Optional[Particles]:
        """Rebuild tonight's particles from the log with more particles."""
        for _ in range(self.replayAttempts):
            n = self.N * self.replayFactor
            p = self._initParticles(n)
            for obs in self.log:
                p = self._step(p, obs, n)
                if p is None:
                    break
            if p is not None:
                return p.take(self.rng.integers(0, len(p), size=self.N))
        return None
