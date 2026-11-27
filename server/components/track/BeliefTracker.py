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
    never ruled out.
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
moment Jack steps on his hideout, so at night end every particle standing on spot X
(and not there before) is evidence for "hideout = X", importance-weighted by how
likely its path was if X were the hideout, relative to how it was sampled. Multiplied
into the previous belief, this is a soft version of intersecting the possible
end-of-night locations, night after night. A small floor share (`hideoutFloor`),
spread over spots in `support` (Jack stands on his hideout, so it is in `support`),
keeps a sampling miss from ruling out the real hideout forever.
"""

import logging
from typing import Dict, FrozenSet, List, Optional, Tuple

import networkx as nx
import numpy as np
from pymitter import EventEmitter

import GraphTraversal as gt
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

# The board never changes, so these are computed once per process.
_DIST: Optional[np.ndarray] = None  # spot-to-spot shortest path lengths, by spot idx
# spot idx -> [(neighbour spot idx, [crossing-id sets, one per connecting path])]
_MOVE_PATHS: Dict[int, List[Tuple[int, List[FrozenSet[str]]]]] = {}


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


def _movePaths(gf: GraphFacade, u: int) -> List[Tuple[int, List[FrozenSet[str]]]]:
    """Same move rule as GraphFacade.getPossibleNormalMoves, cached per spot."""
    if u not in _MOVE_PATHS:
        gJack, gBoard = gf.gJack, gf.gBoard.gBoard
        uid = gJack.idx_id[u]
        out = []
        for vid in nx.neighbors(gJack.gJack, uid):
            sub = gt.subGraphSpotView(gBoard, [uid, vid])
            paths = [
                frozenset(x for x in p if gt.isCrossing(gBoard, x))
                for p in gt.allPaths(sub, uid, vid)
            ]
            out.append((gJack.id_idx[vid], paths))
        _MOVE_PATHS[u] = out
    return _MOVE_PATHS[u]


def _logsumexp(x: np.ndarray, axis: int) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    with np.errstate(divide="ignore"):
        return np.squeeze(m, axis=axis) + np.log(np.sum(np.exp(x - m), axis=axis))


class Particles:
    """Imaginary Jacks.

    loc: (n,) current spot; visited: (n, S) spots visited tonight; hyp: (n,) hideout
    hypothesis steering the moves; ll: (n, S) log-likelihood of the path so far if
    the hideout were each spot; revisit: (n,) whether the last move landed on an
    already visited spot; path: (n, moves+1) spots tonight, in order.
    """

    def __init__(self, loc, visited, hyp, ll, revisit, path):
        self.loc, self.visited, self.hyp, self.ll, self.revisit, self.path = (
            loc, visited, hyp, ll, revisit, path,
        )

    def __len__(self):
        return len(self.loc)

    def take(self, idx) -> "Particles":
        return Particles(
            self.loc[idx],
            self.visited[idx],
            self.hyp[idx],
            self.ll[idx],
            self.revisit[idx],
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
        supportMix: float = 0.02,
        hideoutFloor: float = 0.01,
        replayFactor: int = 10,
        replayAttempts: int = 3,
        seed: Optional[int] = None,
    ):
        self.ee = ee
        self.policeTracker = policeTracker
        self.moveTracker = moveTracker
        self.gf = gf
        self.N = numParticles
        self.goalBias = goalBias
        self.infeasibleWeight = infeasibleWeight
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
        self.resetNight()

        ee.on(NightAdvanced.id, self.onNightAdvanced)
        ee.on(JackKilled.id, self.onJackKilled)
        ee.on(JackMoved.id, self.onJackMoved)
        ee.on(ClueFound.id, self.onClueFound)
        ee.on(EmptyFound.id, self.onEmptyFound)
        ee.on(ArrestFailed.id, self.onArrestFailed)
        ee.on(JackArrivedHideout.id, self.onJackArrivedHideout)

    # ---------- public API ----------

    def locBeliefVector(self) -> np.ndarray:
        if self.p is None:
            return np.zeros(self.S)
        uniform = self.support / self.support.sum()
        particles = np.bincount(self.p.loc, minlength=self.S) / len(self.p)
        return (1 - self.supportMix) * particles + self.supportMix * uniform

    def calcBelief(self) -> Dict[JackLocation, float]:
        return {l: float(p) for l, p in zip(self.spots, self.locBeliefVector())}

    def hideoutBeliefVector(self) -> np.ndarray:
        return self.hideoutBelief.copy()

    def calcHideoutBelief(self) -> Dict[JackLocation, float]:
        return {l: float(p) for l, p in zip(self.spots, self.hideoutBelief)}

    def navGraph(self) -> nx.DiGraph:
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
        self.log: List[tuple] = []  # this night's observations, for replay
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
        kind = ev.kind.value
        if ev.kind == MoveKind.coach:
            kind = "coach2" if self.coachLegDone else "coach1"
            self.coachLegDone = not self.coachLegDone
        support = np.zeros(self.S, dtype=bool)
        for u in np.flatnonzero(self.support):
            support[self._destinations(int(u), kind, police, prev=-1)] = True
        self.support = support
        self._apply(("move", kind, police, movesLeftAfter))

    def onClueFound(self, ev: ClueFound):
        self._apply(("clue", ev.at.idx))

    def onEmptyFound(self, ev: EmptyFound):
        self.support[ev.at.idx] = False  # not visited *so far*; may still go there later
        self._apply(("empty", ev.at.idx))

    def onArrestFailed(self, ev: ArrestFailed):
        self.support[ev.at.idx] = False
        self._apply(("arrest", ev.at.idx))

    def onJackArrivedHideout(self, ev: JackArrivedHideout):
        # Public: the night ended, so Jack is standing on his hideout right now.
        if self.p is None:
            return
        p, prior = self.p, self.hideoutBelief
        with np.errstate(divide="ignore"):
            logPrior = np.log(prior)
        # log q(path): how likely each path was under the sampling mixture over hyps
        logq = _logsumexp(p.ll + logPrior[None, :], axis=1)
        w = np.exp(p.ll[np.arange(len(p)), p.loc] - logq)
        w[p.revisit] = 0.0  # standing on X before would have ended the night then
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
            loc, visited, hyp, np.zeros((n, self.S)), np.zeros(n, dtype=bool), loc[:, None]
        )

    def _apply(self, op: tuple):
        if self.p is None:
            return
        self.log.append(op)
        res = self._step(self.p, op, self.N)
        if res is None:
            res = self._replay()
        if res is None:
            self.depletions += 1
            logging.warning(f"belief: no particle consistent with {op[0]}, skipping it")
            return
        self.p = res

    def _step(self, p: Particles, op: tuple, refillTo: int) -> Optional[Particles]:
        kind = op[0]
        if kind == "move":
            p = self._move(p, op[1], op[2], op[3])
        elif kind == "empty":
            p = p.take(~p.visited[:, op[1]])
        elif kind == "clue":
            p = p.take(p.visited[:, op[1]])
        elif kind == "arrest":
            p = p.take(p.loc != op[1])
        else:
            raise ValueError(kind)
        if len(p) == 0:
            return None
        if len(p) < refillTo:
            p = p.take(self.rng.integers(0, len(p), size=refillTo))
        return p

    def _move(
        self, p: Particles, kind: str, police: FrozenSet[str], movesLeftAfter: int
    ) -> Particles:
        newLoc = np.full(len(p), -1, dtype=np.int64)
        ll = p.ll.copy()
        # the second coach leg also depends on where the coach started
        prev = p.path[:, -2] if kind == "coach2" else np.full(len(p), -1)
        for u, pv in {(int(a), int(b)) for a, b in zip(p.loc, prev)}:
            members = np.flatnonzero((p.loc == u) & (prev == pv))
            legal = np.array(self._destinations(u, kind, police, pv), dtype=np.int64)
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
            newLoc[members] = legal[choice]
            ll[members] += logp[choice]
        alive = newLoc >= 0
        p = Particles(p.loc, p.visited, p.hyp, ll, p.revisit, p.path).take(alive)
        p.loc = newLoc[alive]
        p.path = np.concatenate([p.path, p.loc[:, None]], axis=1)
        rows = np.arange(len(p))
        p.revisit = p.visited[rows, p.loc]
        p.visited = p.visited.copy()
        p.visited[rows, p.loc] = True
        return p

    def _destinations(self, u: int, kind: str, police: FrozenSet[str], prev: int) -> List[int]:
        """Where a Jack on spot u can go with a move of this kind (rulebook pp. 15, 19-20)."""
        if kind == "normal":
            return self._legalMoves(u, police)
        if kind == "alley":
            return _alley(self.gf, u)
        if kind == "coach1":  # needs a second leg that doesn't come back to u
            return [v for v in _adjacent(self.gf, u) if any(w != u for w in _adjacent(self.gf, v))]
        if kind == "coach2":
            return [v for v in _adjacent(self.gf, u) if v != prev]
        raise ValueError(kind)

    def _legalMoves(self, u: int, police: FrozenSet[str]) -> List[int]:
        # legal if at least one connecting path avoids every police-held crossing
        return [
            v for v, paths in _movePaths(self.gf, u) if any(not (p & police) for p in paths)
        ]

    def _replay(self) -> Optional[Particles]:
        """Rebuild tonight's particles from the log with more particles."""
        for _ in range(self.replayAttempts):
            n = self.N * self.replayFactor
            p = self._initParticles(n)
            for op in self.log:
                p = self._step(p, op, n)
                if p is None:
                    break
            if p is not None:
                return p.take(self.rng.integers(0, len(p), size=self.N))
        return None
