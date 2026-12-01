"""Actions and observations of the RL env (doc/rl-review.md R2).

Actions point at board nodes; everything illegal is masked out.
  Jack   (3S + 2): normal(spot) | alley(spot) | coach(spot) | declare | don't declare
  Police (C + 2S): move(crossing) | search(spot) | arrest(spot)
with S spots (195) and C crossings (234), indexed by `JackLocation.idx` and
`PoliceLocation.idx`.

Observations are per-node feature tables plus global features, ready for a plain
network (flatten) or a graph network (one row per node). All values are in [0, 1].
  Jack:   only what a Jack player sees (B8).
  Police: public information + the belief tracker; `privileged` holds the hidden
          truth for the police *critic* only (R5). Never feed it to the actor.
"""

import numpy as np
from gymnasium import spaces

from commands.command import Command
from commands.jack_commands import (
    DeclareEscape,
    MoveJackAlley,
    MoveJackCoach,
    MoveJackNormal,
    SkipDeclare,
)
from commands.police_commands import MovePolice, PoliceSearch
from components.graph.graph_facade import GraphFacade
from components.track.actor import Actor
from components.track.actor_type import ActorType
from components.track.belief.board_cache import distances
from components.track.move_kind import MoveKind
from fsm.clues_and_suspicion import CluesAndSuspicion
from fsm.escape_the_night import EscapeTheNight
from fsm.hunting_the_monster import HuntingTheMonster
from rl.side import Side

OFFICERS = [
    ActorType.police_1,
    ActorType.police_2,
    ActorType.police_3,
    ActorType.police_4,
    ActorType.police_5,
]
NIGHTS = 4
MAX_MOVES = 19  # most moves a night can give (Time of the Crime at V)

JACK_SPOT_FEATURES = [
    "jack_here",
    "hideout",
    "crime_scene_tonight",
    "crime_scene_earlier",
    "clue",
    "searched_empty",
    "arrest_failed",
    "red_marked",
    "hideout_distance",  # shortest normal-move path to Jack's hideout / longest such path
]
JACK_CROSSING_FEATURES = [f"officer_{i + 1}_here" for i in range(5)] + ["yellow_marked"]
JACK_GLOBALS = [f"night_{n}" for n in range(NIGHTS)] + [
    "moves_left",
    "coach_left",
    "alley_left",
    "coach_second_leg",
    "declare_pending",
]
POLICE_SPOT_FEATURES = [
    "location_belief",
    "hideout_belief",
    "crime_scene_tonight",
    "crime_scene_earlier",
    "clue",
    "searched_empty",
    "arrest_failed",
    "choosable_now",
    "searched_by_active",
    "red_marked",
]
POLICE_CROSSING_FEATURES = [f"officer_{i + 1}_here" for i in range(5)] + [
    "active_officer_here",
    "moved_this_turn",
    "yellow_marked",
]
POLICE_GLOBALS = (
    [f"night_{n}" for n in range(NIGHTS)]
    + ["moves_left", "coach_left", "alley_left"]
    + ["phase_move", "phase_choose_action", "phase_continue_search"]
    + [f"active_officer_{i + 1}" for i in range(5)]
    + [f"jack_last_move_{k.value}" for k in MoveKind]
)
# the police critic's hidden truth, one value per spot (R5): never the actor's input
PRIVILEGED = [
    "jack_location",
    "hideout",
    "jack_distance",
    "hideout_distance",  # path length to Jack's spot / his hideout, / longest path
]


class Encoding:
    def __init__(self, gf: GraphFacade):
        self.gf = gf
        self.S = len(gf.getAllSpots())
        self.C = len(gf.getAllCrossings())
        self.nJack = 3 * self.S + 2
        self.nPolice = self.C + 2 * self.S
        self.DECLARE, self.SKIP = 3 * self.S, 3 * self.S + 1
        self.red = np.zeros(self.S, np.float32)
        self.red[[s.idx for s in gf.getMarkedSpots_red()]] = 1
        self.yellow = np.zeros(self.C, np.float32)
        self.yellow[[c.idx for c in gf.getMarkedSpots_yellow()]] = 1
        d = distances(gf).astype(np.float32)  # spot-to-spot path lengths, shared cache
        self.distance = np.minimum(d / d[d < 10_000].max(), 1.0)  # unreachable -> 1

    # ---------- actions ----------

    def jackAction(self, cmd: Command) -> int:
        if isinstance(cmd, DeclareEscape):
            return self.DECLARE
        if isinstance(cmd, SkipDeclare):
            return self.SKIP
        kind = {MoveJackNormal: 0, MoveJackAlley: 1, MoveJackCoach: 2}[type(cmd)]
        return kind * self.S + cmd.to.idx

    def policeAction(self, cmd: Command) -> int:
        if isinstance(cmd, MovePolice):
            return cmd.to.idx
        offset = self.C if isinstance(cmd, PoliceSearch) else self.C + self.S
        return offset + cmd.at.idx

    def legalActions(self, agent: Side, cmds: list[Command]) -> dict[int, Command]:
        encode = self.jackAction if agent == Side.jack else self.policeAction
        return {encode(c): c for c in cmds}

    def mask(self, agent: Side, legal: dict[int, Command]) -> np.ndarray:
        m = np.zeros(self.nJack if agent == Side.jack else self.nPolice, np.int8)
        m[list(legal)] = 1
        return m

    # ---------- spaces ----------

    def observationSpace(self, agent: Side) -> spaces.Dict:
        def box(*shape):
            return spaces.Box(0, 1, shape, np.float32)

        if agent == Side.jack:
            obs = {
                "spots": box(self.S, len(JACK_SPOT_FEATURES)),
                "crossings": box(self.C, len(JACK_CROSSING_FEATURES)),
                "globals": box(len(JACK_GLOBALS)),
            }
            n = self.nJack
        else:
            obs = {
                "spots": box(self.S, len(POLICE_SPOT_FEATURES)),
                "crossings": box(self.C, len(POLICE_CROSSING_FEATURES)),
                "globals": box(len(POLICE_GLOBALS)),
                "privileged": spaces.Dict({k: box(self.S) for k in PRIVILEGED}),
            }
            n = self.nPolice
        return spaces.Dict(
            {
                "observation": spaces.Dict(obs),
                "action_mask": spaces.Box(0, 1, (n,), np.int8),
            }
        )

    def actionSpace(self, agent: Side) -> spaces.Discrete:
        return spaces.Discrete(self.nJack if agent == Side.jack else self.nPolice)

    # ---------- observations ----------

    def _spots(self, locations) -> np.ndarray:
        v = np.zeros(self.S, np.float32)
        v[[loc.idx for loc in locations if loc is not None]] = 1
        return v

    def _common(self, game):
        tf = game.trackingFacade
        rec = tf.publicRecord
        officers = np.zeros((self.C, 5), np.float32)
        for i, a in enumerate(OFFICERS):
            loc = tf.getPoliceLocation(Actor(actorType=a))
            if loc is not None:
                officers[loc.idx, i] = 1
        night = np.eye(NIGHTS, dtype=np.float32)[min(tf.getNight(), NIGHTS - 1)]
        tokens = tf.specialMoveTracker
        resources = np.array(
            [
                tf.moveTracker.getMovesLeft() / MAX_MOVES,
                min(tokens.coachLeft, 3) / 3,
                min(tokens.alleyLeft, 2) / 2,
            ],
            np.float32,
        )
        public = [
            self._spots(rec.crimeScenesTonight),
            self._spots(rec.crimeScenesEarlier),
            self._spots(rec.cluesTonight),
            self._spots(rec.emptyTonight),
            self._spots(rec.failedArrestsTonight),
        ]
        return officers, night, resources, public

    def jackObservation(self, game) -> dict[str, np.ndarray]:
        tf = game.trackingFacade
        state = game.fsm.currentState
        officers, night, resources, public = self._common(game)
        spots = np.stack(
            [self._spots([tf.getJackLoc()]), self._spots([tf.getJackGoal()])]
            + public
            + [self.red, self.distance[:, tf.getJackGoal().idx]],
            axis=1,
        )
        flags = np.array(
            [
                float(tf.specialMoveTracker.coachInProgress),
                float(isinstance(state, EscapeTheNight) and state.declarePending),
            ],
            np.float32,
        )
        return {
            "spots": spots,
            "crossings": np.concatenate([officers, self.yellow[:, None]], axis=1),
            "globals": np.concatenate([night, resources, flags]),
        }

    def policeObservation(self, game) -> dict[str, np.ndarray]:
        tf = game.trackingFacade
        state = game.fsm.currentState
        officers, night, resources, public = self._common(game)
        active = tf.getActiveActor()
        activeIdx = OFFICERS.index(active.actorType) if active.actorType in OFFICERS else -1

        choosable, searched = np.zeros(self.S, np.float32), np.zeros(self.S, np.float32)
        phase = np.zeros(3, np.float32)
        moved = np.zeros(self.C, np.float32)
        if isinstance(state, HuntingTheMonster):
            phase[0] = 1
            done = OFFICERS[:activeIdx]  # officers move in order 1..5
        else:
            done = OFFICERS
        if isinstance(state, CluesAndSuspicion):
            phase[2 if state.searching else 1] = 1
            choosable = self._spots(state.choosableSpots())
            searched = self._spots(state.searched)
        for a in done:
            loc = tf.getPoliceLocation(Actor(actorType=a))
            if loc is not None:
                moved[loc.idx] = 1
        activeHere = officers[:, activeIdx] if activeIdx >= 0 else np.zeros(self.C, np.float32)
        activeOneHot = np.zeros(5, np.float32)
        if activeIdx >= 0:
            activeOneHot[activeIdx] = 1
        lastMove = np.zeros(len(MoveKind), np.float32)
        if tf.specialMoveTracker.lastMoveKind is not None:
            lastMove[list(MoveKind).index(tf.specialMoveTracker.lastMoveKind)] = 1

        bt = tf.beliefTracker
        spots = np.stack(
            [bt.locBeliefVector().astype(np.float32), bt.hideoutBeliefVector().astype(np.float32)]
            + public
            + [choosable, searched, self.red],
            axis=1,
        )
        return {
            "spots": spots,
            "crossings": np.concatenate([officers, activeHere[:, None], moved[:, None], self.yellow[:, None]], axis=1),
            "globals": np.concatenate([night, resources, phase, activeOneHot, lastMove]),
            # hidden truth, for the police critic only (R5); never the actor's input
            "privileged": self._privileged(tf),
        }

    def _privileged(self, tf) -> dict[str, np.ndarray]:
        """The hidden truth for the police critic; zeros where it's unknown (a
        reported Jack, played outside the engine: only the actor is used then)."""
        jack, goal = tf.getJackLoc(), tf.getJackGoal()
        unknown = np.zeros(self.S, np.float32)
        return {
            "jack_location": self._spots([jack]),
            "hideout": self._spots([goal]),
            "jack_distance": self.distance[:, jack.idx] if jack is not None else unknown,
            "hideout_distance": self.distance[:, goal.idx] if goal is not None else unknown,
        }
