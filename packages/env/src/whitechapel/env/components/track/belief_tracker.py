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

import networkx as nx
import numpy as np
from pymitter import EventEmitter

from whitechapel.env.components.graph.board_loader import loadBoard
from whitechapel.env.components.graph.jack_location import JackLocation
from whitechapel.env.components.track.belief.belief_settings import BeliefSettings
from whitechapel.env.components.track.belief.evidence import Evidence
from whitechapel.env.components.track.belief.evidence_kind import EvidenceKind
from whitechapel.env.components.track.belief.log_math import logsumexp
from whitechapel.env.components.track.belief.move_context import MoveContext
from whitechapel.env.components.track.belief.move_obs import MoveObs
from whitechapel.env.components.track.belief.particle_step import ParticleStep
from whitechapel.env.components.track.belief.particles import Particles
from whitechapel.env.components.track.move_kind import MoveKind
from whitechapel.env.events.game_events import NightAdvanced
from whitechapel.env.events.jack_events import ClueFound, EmptyFound, JackArrivedHideout, JackKilled, JackMoved
from whitechapel.env.events.police_events import ArrestFailed

Observation = MoveObs | Evidence

log = logging.getLogger(__name__)


class BeliefTracker:
    """The police belief, tracked (a PoliceBelief, police_belief.py): the filter
    above, fed by the game's events."""

    tracked = True

    def __init__(self, ee: EventEmitter, context: MoveContext, settings: BeliefSettings, seed: int | None):
        self.context = context
        self.settings = settings
        self.rng = np.random.default_rng(seed)
        self.board = loadBoard()
        self.spots: list[JackLocation] = self.board.gJack.getAllLocations()  # index == spot idx
        self.S = len(self.spots)
        self.dist = self.board.spotDistances
        self._hideout = self._uniformHideouts()
        self._depletions = 0  # filters skipped because nothing consistent was left
        self.resetNight()
        self._subscribe(ee)

    def _uniformHideouts(self) -> np.ndarray:
        """Every possible hideout alike: the belief before any night has ended."""
        belief = np.zeros(self.S)
        belief[[h.idx for h in self.board.gJack.getPossibleHideouts()]] = 1.0
        return belief / belief.sum()

    def _subscribe(self, ee: EventEmitter) -> None:
        ee.on(NightAdvanced.id, self.onNightAdvanced)
        ee.on(JackKilled.id, self.onJackKilled)
        ee.on(JackMoved.id, self.onJackMoved)
        ee.on(ClueFound.id, self.onClueFound)
        ee.on(EmptyFound.id, self.onEmptyFound)
        ee.on(ArrestFailed.id, self.onArrestFailed)
        ee.on(JackArrivedHideout.id, self.onJackArrivedHideout)

    # ---------- the belief (PoliceBelief) ----------

    def locationBelief(self) -> np.ndarray:
        if self.p is None:
            return np.zeros(self.S)
        uniform = self.support / self.support.sum()
        particles = np.bincount(self.p.loc, minlength=self.S) / len(self.p)
        return (1 - self.settings.supportMix) * particles + self.settings.supportMix * uniform

    def hideoutBelief(self) -> np.ndarray:
        return self._hideout.copy()

    def visitedShare(self) -> np.ndarray:
        """Per spot, the share of particles that visited it tonight: how likely
        Jack has been there (e.g. where a search is most likely to find a clue)."""
        if self.p is None:
            return np.zeros(self.S)
        return self.p.visited.mean(axis=0)

    def depletions(self) -> int:
        return self._depletions

    def navGraph(self) -> nx.DiGraph:
        """Paths Jack may have taken tonight, for the UI.

        Nodes: spots on any surviving particle path, with `prob` = current location
        belief. Edges: moves those paths made, with `weight` = share of particles
        that made that move.
        """
        g = nx.DiGraph()
        if self.p is None:
            return g
        attrs = self.board.gJack.graph.nodes
        belief = self.locationBelief()
        for i in np.unique(self.p.path):
            sid = self.spots[int(i)].id
            g.add_node(sid, **attrs[sid], prob=float(belief[i]))
        if self.p.path.shape[1] > 1:
            pairs = np.stack([self.p.path[:, :-1], self.p.path[:, 1:]], axis=-1).reshape(-1, 2)
            edges, counts = np.unique(pairs, axis=0, return_counts=True)
            for (u, v), c in zip(edges, counts, strict=False):
                g.add_edge(
                    self.spots[int(u)].id,
                    self.spots[int(v)].id,
                    weight=float(c) / len(self.p),
                )
        return g

    # ---------- event handlers ----------

    def resetNight(self):
        self.starts: list[int] = []
        self.log: list[Observation] = []  # this night's observations, for replay
        self.p: Particles | None = None
        self.support = np.zeros(self.S, dtype=bool)  # superset of possible spots
        self.coachLegDone = False  # first coach leg made, second pending

    def onNightAdvanced(self, ev: NightAdvanced):
        self.resetNight()

    def onJackKilled(self, ev: JackKilled):
        if self.log:  # a kill after moves means a new night without NightAdvanced
            self.resetNight()
        self.starts.append(ev.at.idx)
        self.support[ev.at.idx] = True
        self.p = self._initParticles(self.settings.particles)

    def onJackMoved(self, ev: JackMoved):
        if self.p is None:
            return
        police = self.context.policeCrossings()
        movesLeftAfter = self.context.movesLeftAfterMove()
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
        p, prior = self.p, self._hideout
        with np.errstate(divide="ignore"):
            logPrior = np.log(prior)
        # log q(path): how likely each path was under the sampling mixture over hyps
        logq = logsumexp(p.ll + logPrior[None, :], axis=1)
        w = np.exp(p.ll[np.arange(len(p)), p.loc] - logq)
        post = prior * np.bincount(p.loc, weights=w, minlength=self.S)
        floor = prior * self.support
        if post.sum() > 0 and floor.sum() > 0:
            self._hideout = (1 - self.settings.hideoutFloor) * post / post.sum() + (
                self.settings.hideoutFloor * floor / floor.sum()
            )
        elif floor.sum() > 0:
            self._hideout = floor / floor.sum()

    # ---------- particle machinery ----------

    def _initParticles(self, n: int) -> Particles:
        loc = self.rng.choice(np.array(self.starts, dtype=np.int64), size=n)
        visited = np.zeros((n, self.S), dtype=bool)
        visited[:, self.starts] = True  # double event: both crime scenes are on his sheet
        hyp = self.rng.choice(self.S, size=n, p=self._hideout)
        return Particles(loc, visited, hyp, np.zeros((n, self.S), dtype=np.float32), loc[:, None])

    def _apply(self, obs: Observation):
        if self.p is None:
            return
        self.log.append(obs)
        res = self._step(self.p, obs, self.settings.particles)
        if res is None:
            res = self._replay()
        if res is None:
            self._depletions += 1
            log.warning("belief: no particle consistent with %s, skipping it", obs)
            return
        self.p = res

    def _step(self, p: Particles, obs: Observation, refillTo: int) -> Particles | None:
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

    def _move(self, p: Particles, step: ParticleStep, police: frozenset[str], movesLeftAfter: int) -> Particles:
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
            logw = self.settings.goalBias * (self.dist[u][None, :] - d)  # +1 closer, -1 further
            logw = logw + np.where(d <= movesLeftAfter, 0.0, np.log(self.settings.infeasibleWeight))
            logp = logw - logsumexp(logw, axis=0)[None, :]
            # sample with each particle's own hypothesis (Gumbel-max trick)
            g = self.rng.gumbel(size=(len(legal), len(members)))
            choice = np.argmax(logw[:, p.hyp[members]] + g, axis=0)
            if self.settings.wanderMix > 0:  # sometimes a uniformly random legal step
                logp = np.logaddexp(
                    np.log1p(-self.settings.wanderMix) + logp, np.log(self.settings.wanderMix / len(legal))
                )
                wander = self.rng.random(len(members)) < self.settings.wanderMix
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

    def _destinations(self, u: int, step: ParticleStep, police: frozenset[str], prev: int) -> list[int]:
        """Where a Jack on spot u can go with this step (rulebook pp. 15, 19-20)."""
        if step == ParticleStep.NORMAL:
            return self.board.normalMoves(u, police)
        if step == ParticleStep.ALLEY:
            return self.board.alleyDestinations[u]
        if step == ParticleStep.COACH_FIRST:
            return self.board.coachFirstLegs(u)
        if step == ParticleStep.COACH_SECOND:
            return self.board.coachSecondLegs(u, prev)
        raise ValueError(step)

    def _replay(self) -> Particles | None:
        """Rebuild tonight's particles from the log with more particles."""
        for _ in range(self.settings.replayAttempts):
            n = self.settings.particles * self.settings.replayFactor
            p = self._initParticles(n)
            for obs in self.log:
                p = self._step(p, obs, n)
                if p is None:
                    break
            if p is not None:
                return p.take(self.rng.integers(0, len(p), size=self.settings.particles))
        return None
