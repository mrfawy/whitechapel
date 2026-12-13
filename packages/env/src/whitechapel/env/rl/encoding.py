"""Actions and observations of the RL env (doc/rl-review.md R2).

Actions point at board nodes; everything illegal is masked out.
  Jack   (3S + 2): normal(spot) | alley(spot) | coach(spot) | declare | don't declare
  Police (C + 2S): move(crossing) | search(spot) | arrest(spot)
with S spots (195) and C crossings (234), indexed by `JackLocation.idx` and
`PoliceLocation.idx`. Read and make action indices with Encoding's decoders and
encoders (jackMoveKind, policeTarget, ...), never by index arithmetic.

Observations are per-node feature tables plus global features, ready for a plain
network (flatten) or a graph network (one row per node). All values are in [0, 1].
  Jack:   only what a Jack player sees (B8).
  Police: public information + the belief tracker; `privileged` holds the hidden
          truth for the police *critic* only (R5). Never feed it to the actor.

The feature-name lists below only size the observation spaces and name the
columns for readers; the real column order is the order the observation methods
stack them in (`np.stack`, `np.concatenate`), kept equal to the lists. That
order, the action order and both privileged orders (agents/networks: `flatten` sorts
the privileged keys, `nodeInputs` takes them in PRIVILEGED_FIELDS' order) are baked
into every trained network's weights: never reorder them.
"""

from collections.abc import Collection

import numpy as np
from gymnasium import spaces

from whitechapel.core.observation_keys import ACTION_MASK, OBSERVATION, PRIVILEGED
from whitechapel.env.commands.command import Command
from whitechapel.env.commands.jack_commands import (
    DeclareEscape,
    MoveJackAlley,
    MoveJackCoach,
    MoveJackNormal,
    SkipDeclare,
)
from whitechapel.env.commands.police_commands import MovePolice, PoliceArrest, PoliceSearch
from whitechapel.env.components.graph.board_loader import loadBoard
from whitechapel.env.components.graph.graph_facade import GraphFacade
from whitechapel.env.components.track.actor import Actor
from whitechapel.env.components.track.actor_type import OFFICERS
from whitechapel.env.components.track.move_kind import MoveKind
from whitechapel.env.components.track.move_track import MOST_MOVES
from whitechapel.env.components.track.nights import LAST_NIGHT, MOST_ALLEY_MOVES, MOST_COACH_MOVES, NIGHTS
from whitechapel.env.fsm.clues_and_suspicion import CluesAndSuspicion
from whitechapel.env.fsm.escape_the_night import EscapeTheNight
from whitechapel.env.fsm.hunting_the_monster import HuntingTheMonster
from whitechapel.env.game import Game
from whitechapel.env.rl.game_facts import activeActor, hideoutSpot
from whitechapel.env.rl.police_action_kind import PoliceActionKind
from whitechapel.env.rl.side import Side

# Jack's move actions: one block of S per kind, in this order
JACK_MOVE_KINDS = (MoveKind.normal, MoveKind.alley, MoveKind.coach)
JACK_MOVE_COMMANDS = {MoveJackNormal: MoveKind.normal, MoveJackAlley: MoveKind.alley, MoveJackCoach: MoveKind.coach}
# the police's turn: moving the officers, then each officer's first clue action, then searching on
POLICE_PHASES = ("move", "choose_action", "continue_search")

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
JACK_CROSSING_FEATURES = [f"officer_{i + 1}_here" for i in range(len(OFFICERS))] + ["yellow_marked"]
JACK_GLOBALS = [f"night_{n}" for n in range(len(NIGHTS))] + [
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
POLICE_CROSSING_FEATURES = [f"officer_{i + 1}_here" for i in range(len(OFFICERS))] + [
    "active_officer_here",
    "moved_this_turn",
    "yellow_marked",
]
POLICE_GLOBALS = (
    [f"night_{n}" for n in range(len(NIGHTS))]
    + ["moves_left", "coach_left", "alley_left"]
    + [f"phase_{phase}" for phase in POLICE_PHASES]
    + [f"active_officer_{i + 1}" for i in range(len(OFFICERS))]
    + [f"jack_last_move_{k.value}" for k in MoveKind]
)
# the police critic's hidden truth, one value per spot (R5): never the actor's input
PRIVILEGED_FIELDS = [
    "jack_location",
    "hideout",
    "jack_distance",
    "hideout_distance",  # path length to Jack's spot / his hideout, / longest path
]


class Encoding:
    """The board's actions and observations for both sides (the module's docstring)."""

    def __init__(self, gf: GraphFacade):
        self.gf = gf
        self.S = len(gf.getAllSpots())
        self.C = len(gf.getAllCrossings())
        jackMoves = len(JACK_MOVE_KINDS) * self.S
        self.nJack = jackMoves + 2
        self.nPolice = self.C + 2 * self.S
        self.DECLARE, self.SKIP = jackMoves, jackMoves + 1
        self.red = np.zeros(self.S, np.float32)
        self.red[[s.idx for s in gf.getRedSpots()]] = 1
        self.yellow = np.zeros(self.C, np.float32)
        self.yellow[[c.idx for c in gf.getYellowCrossings()]] = 1
        d = loadBoard().spotDistances.astype(np.float32)  # spot-to-spot path lengths
        self.distance = d / loadBoard().longestPath  # in [0, 1]

    # ---------- actions ----------

    def jackAction(self, cmd: Command) -> int:
        """A Jack command's action index."""
        if isinstance(cmd, DeclareEscape):
            return self.DECLARE
        if isinstance(cmd, SkipDeclare):
            return self.SKIP
        if isinstance(cmd, MoveJackNormal | MoveJackAlley | MoveJackCoach):
            return self.jackMove(JACK_MOVE_COMMANDS[type(cmd)], cmd.to.idx)
        raise ValueError(f"{cmd} is not one of Jack's commands")

    def policeAction(self, cmd: Command) -> int:
        """A police command's action index."""
        if isinstance(cmd, MovePolice):
            return self.policeMove(cmd.to.idx)
        if isinstance(cmd, PoliceSearch):
            return self.policeSearch(cmd.at.idx)
        if isinstance(cmd, PoliceArrest):
            return self.policeArrest(cmd.at.idx)
        raise ValueError(f"{cmd} is not one of the police's commands")

    # Jack: kind-major blocks of S move actions, then declare and stay silent

    def jackMove(self, kind: MoveKind, spot: int) -> int:
        """The action moving Jack to `spot` (an idx) by `kind`."""
        return JACK_MOVE_KINDS.index(kind) * self.S + spot

    def isJackMove(self, action: int) -> bool:
        """A move (not declaring or staying silent)."""
        return action < self.DECLARE

    def jackMoveKind(self, action: int) -> MoveKind:
        """How a move action moves Jack."""
        return JACK_MOVE_KINDS[action // self.S]

    def jackMoveSpot(self, action: int) -> int:
        """Where a move action takes Jack (a spot idx)."""
        return action % self.S

    # Police: C move actions, then S search and S arrest actions

    def policeMove(self, crossing: int) -> int:
        return crossing

    def policeSearch(self, spot: int) -> int:
        return self.C + spot

    def policeArrest(self, spot: int) -> int:
        return self.C + self.S + spot

    def policeActionKind(self, action: int) -> PoliceActionKind:
        if action < self.C:
            return PoliceActionKind.move
        return PoliceActionKind.search if action < self.C + self.S else PoliceActionKind.arrest

    def policeTarget(self, action: int) -> int:
        """The crossing idx a move goes to, or the spot idx searched or arrested at."""
        kind = self.policeActionKind(action)
        if kind == PoliceActionKind.move:
            return action
        return action - self.C - (0 if kind == PoliceActionKind.search else self.S)

    def legalActions(self, agent: Side, cmds: list[Command]) -> dict[int, Command]:
        encode = self.jackAction if agent == Side.jack else self.policeAction
        return {encode(c): c for c in cmds}

    def mask(self, agent: Side, legal: Collection[int]) -> np.ndarray:
        m = np.zeros(self.nJack if agent == Side.jack else self.nPolice, np.int8)
        m[list(legal)] = 1
        return m

    # ---------- spaces ----------

    def observationSpace(self, agent: Side) -> spaces.Dict:
        def box(*shape):
            return spaces.Box(0, 1, shape, np.float32)

        obs: dict[str, spaces.Space]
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
                PRIVILEGED: spaces.Dict({k: box(self.S) for k in PRIVILEGED_FIELDS}),
            }
            n = self.nPolice
        return spaces.Dict(
            {
                OBSERVATION: spaces.Dict(obs),
                ACTION_MASK: spaces.Box(0, 1, (n,), np.int8),
            }
        )

    def actionSpace(self, agent: Side) -> spaces.Discrete:
        return spaces.Discrete(self.nJack if agent == Side.jack else self.nPolice)

    # ---------- observations ----------

    def _spots(self, locations) -> np.ndarray:
        v = np.zeros(self.S, np.float32)
        v[[loc.idx for loc in locations if loc is not None]] = 1
        return v

    def _common(self, game: Game):
        tf = game.trackingFacade
        rec = tf.publicRecord
        officers = np.zeros((self.C, len(OFFICERS)), np.float32)
        for i, a in enumerate(OFFICERS):
            loc = tf.getPoliceLocation(Actor(actorType=a))
            if loc is not None:
                officers[loc.idx, i] = 1
        night = np.eye(len(NIGHTS), dtype=np.float32)[min(tf.getNight(), LAST_NIGHT)]
        resources = np.array(
            [
                tf.movesLeft() / MOST_MOVES,
                min(tf.coachLeft(), MOST_COACH_MOVES) / MOST_COACH_MOVES,
                min(tf.alleyLeft(), MOST_ALLEY_MOVES) / MOST_ALLEY_MOVES,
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

    def jackObservation(self, game: Game) -> dict[str, np.ndarray]:
        tf = game.trackingFacade
        state = game.fsm.currentState
        officers, night, resources, public = self._common(game)
        spots = np.stack(  # the columns of JACK_SPOT_FEATURES
            [self._spots([tf.getJackLoc()]), self._spots([tf.getJackGoal()])]
            + public
            + [self.red, self.distance[:, hideoutSpot(game)]],
            axis=1,
        )
        flags = np.array(
            [
                float(tf.coachInProgress()),
                float(isinstance(state, EscapeTheNight) and state.declarePending),
            ],
            np.float32,
        )
        return {
            "spots": spots,
            "crossings": np.concatenate([officers, self.yellow[:, None]], axis=1),
            "globals": np.concatenate([night, resources, flags]),
        }

    def policeObservation(self, game: Game) -> dict[str, np.ndarray | dict[str, np.ndarray]]:
        tf = game.trackingFacade
        state = game.fsm.currentState
        officers, night, resources, public = self._common(game)
        active = self._activeOfficer(game)
        choosable, searched = self._clueSpots(state)
        bt = tf.belief
        spots = np.stack(  # the columns of POLICE_SPOT_FEATURES
            [bt.locBeliefVector().astype(np.float32), bt.hideoutBeliefVector().astype(np.float32)]
            + public
            + [choosable, searched, self.red],
            axis=1,
        )
        activeHere, moved = self._activeHere(officers, active), self._movedThisTurn(tf, state, active)
        return {
            "spots": spots,
            # the columns of POLICE_CROSSING_FEATURES
            "crossings": np.concatenate([officers, activeHere[:, None], moved[:, None], self.yellow[:, None]], axis=1),
            "globals": np.concatenate(  # the values of POLICE_GLOBALS
                [night, resources, self._phase(state), self._oneHot(active, len(OFFICERS)), self._lastMove(tf)]
            ),
            # hidden truth, for the police critic only (R5); never the actor's input
            PRIVILEGED: self._privileged(tf),
        }

    @staticmethod
    def _activeOfficer(game: Game) -> int:
        """The active officer's place in OFFICERS (-1: no officer is active)."""
        actorType = activeActor(game).actorType
        return OFFICERS.index(actorType) if actorType in OFFICERS else -1

    def _clueSpots(self, state) -> tuple[np.ndarray, np.ndarray]:
        """While officers look for clues: the spots the active officer may choose,
        and those searched this turn; zeros otherwise."""
        if isinstance(state, CluesAndSuspicion):
            return self._spots(state.choosableSpots()), self._spots(state.searched)
        return np.zeros(self.S, np.float32), np.zeros(self.S, np.float32)

    def _activeHere(self, officers: np.ndarray, active: int) -> np.ndarray:
        """Per crossing, whether the active officer stands on it."""
        return officers[:, active] if active >= 0 else np.zeros(self.C, np.float32)

    def _movedThisTurn(self, tf, state, active: int) -> np.ndarray:
        """Per crossing, whether an officer who has moved this turn stands on it:
        while moving, the officers before the active one (they move in order
        1..5); after the moves, all of them."""
        done = OFFICERS[:active] if isinstance(state, HuntingTheMonster) else OFFICERS
        moved = np.zeros(self.C, np.float32)
        for officer in done:
            loc = tf.getPoliceLocation(Actor(actorType=officer))
            if loc is not None:
                moved[loc.idx] = 1
        return moved

    @staticmethod
    def _phase(state) -> np.ndarray:
        """The POLICE_PHASES one-hot (all zero outside the police's turn)."""
        phase = np.zeros(len(POLICE_PHASES), np.float32)
        if isinstance(state, HuntingTheMonster):
            phase[POLICE_PHASES.index("move")] = 1
        if isinstance(state, CluesAndSuspicion):
            phase[POLICE_PHASES.index("continue_search" if state.searching else "choose_action")] = 1
        return phase

    @staticmethod
    def _oneHot(index: int, size: int) -> np.ndarray:
        """`size` zeros with a 1 at `index` (none for -1)."""
        v = np.zeros(size, np.float32)
        if index >= 0:
            v[index] = 1
        return v

    @staticmethod
    def _lastMove(tf) -> np.ndarray:
        """The MoveKind one-hot of Jack's last move (public: the move track); zeros before his first."""
        kind = tf.lastMoveKind()
        return Encoding._oneHot(list(MoveKind).index(kind) if kind is not None else -1, len(MoveKind))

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
