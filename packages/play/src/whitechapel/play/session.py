import copy
import logging
import random

from whitechapel.core.policy import Policy
from whitechapel.env.commands.command import Command
from whitechapel.env.commands.game_commands import NightSetup
from whitechapel.env.commands.police_commands import PoliceArrest, PoliceSearch
from whitechapel.env.components.track.actor import Actor
from whitechapel.env.components.track.actor_type import ActorType
from whitechapel.env.fsm.clues_and_suspicion import CluesAndSuspicion
from whitechapel.env.fsm.escape_the_night import EscapeTheNight
from whitechapel.env.fsm.game_end_state import GameEndState
from whitechapel.env.fsm.game_options import GameOptions
from whitechapel.env.fsm.game_status import GameStatus
from whitechapel.env.fsm.hell import Hell
from whitechapel.env.fsm.hunting_the_monster import HuntingTheMonster
from whitechapel.env.game import Game
from whitechapel.env.rl.encoding import Encoding
from whitechapel.env.rl.env import OUTCOMES
from whitechapel.env.rl.outcome import Outcome
from whitechapel.env.rl.side import Side
from whitechapel.play.event_log import EventLog
from whitechapel.play.game_facts import GameFacts
from whitechapel.play.labels import describe, outcomeLabel, spot
from whitechapel.play.phase import Phase
from whitechapel.play.played_command import PlayedCommand
from whitechapel.play.policy_view import PolicyView
from whitechapel.play.seat import Seat
from whitechapel.play.suggestion import Suggestion

log = logging.getLogger(__name__)


class Session:
    """A game with a seat per side (doc/rl-review.md R12): the engine every
    client drives, whatever draws it.

    - A **policy** seat moves by itself (`step`, `advance`).
    - A **human** seat plays its own moves (`play`) and may ask its policy for
      suggestions (`suggest`).
    - A **mirrored** seat is played outside the tool; the person at the tool
      enters its public moves (`play`). A mirrored Jack's position stays unknown
      (`GameOptions.jackReported`), and with any mirrored seat each night's setup
      is entered too (`setup`), as it happens at the physical board.

    The modes are seat pairs: `watch` (policy vs policy), `assistPolice` (human
    police vs mirrored Jack), `assistJack` (human Jack vs mirrored police),
    `hotseat` (human vs human: the web client's games).

    A client reads the game through the session only: where it is (`phase`,
    `sideToMove`, `actor`), the facts on the table (`facts`), the running log
    (`log`), and what the policy suggests (`suggestions`).

    The policies are made by the caller (`agents.makePolicy`: a bot by name, or
    a checkpoint), so a session needs no torch of its own. singleNight: the session is over when the first night
    ends (Jack getting home wins), as in the first training stage.

    Every command played is recorded (`history`), so a move can be taken back
    (`undo`) and played again (`redo`): to correct a move mis-entered from the
    board, or to step back and forth through a game to study it.

    The policies' decisions are logged (at INFO, the police's at DEBUG): a
    watched game's trace.
    """

    def __init__(
        self,
        jack: Seat,
        police: Seat,
        jackPolicy: Policy | None = None,
        policePolicy: Policy | None = None,
        seed: int | None = None,
        singleNight: bool = False,
    ):
        self.seats: dict[Side, Seat] = {Side.jack: Seat(jack), Side.police: Seat(police)}
        given = {Side.jack: jackPolicy, Side.police: policePolicy}
        for side, seat in self.seats.items():
            policy = given[side]
            if seat == Seat.policy and policy is None:
                raise ValueError(f"a policy seat needs a policy ({side.value})")
            if seat == Seat.mirrored and policy is not None:
                raise ValueError(f"a mirrored seat is played outside the tool: no policy ({side.value})")
            if policy is not None and policy.side != side:
                raise ValueError(f"{policy} doesn't play {side.value}")
        mirrored = Seat.mirrored in self.seats.values()
        self.gameOptions = GameOptions(setupEntered=mirrored, jackReported=self.seats[Side.jack] == Seat.mirrored)
        # a seed always, even when none is given: the belief tracker draws from it, and undo replays the game
        self.seed = seed if seed is not None else random.randrange(2**31)
        random.seed(self.seed)  # the engine draws a random setup from Python's random
        self.startState = random.getstate()
        self.history: list[PlayedCommand] = []  # the commands played, in order (the setups included)
        self.undone: list[PlayedCommand] = []  # the commands taken back, the next to play again last
        self._suggestions: tuple[tuple[int, int], list[Suggestion]] | None = None  # (played, k), the suggestions
        self._start()
        self.singleNight = singleNight
        self.rng = random.Random(seed)
        self.policies: dict[Side, Policy] = {side: policy for side, policy in given.items() if policy is not None}
        for policy in self.policies.values():
            policy.startEpisode(self.rng)

    # ---------- the modes ----------

    @classmethod
    def watch(
        cls,
        jackPolicy: Policy,
        policePolicy: Policy,
        seed: int | None = None,
        singleNight: bool = False,
    ) -> "Session":
        """Two policies play each other; the setup is random. Without a seed, one
        is drawn and logged, so the game can be watched again."""
        if seed is None:
            seed = random.randrange(10_000)
        session = cls(Seat.policy, Seat.policy, jackPolicy, policePolicy, seed, singleNight)
        for side, policy in session.policies.items():
            log.info("%s: %s", side.value, policy.label)
        hideout, crime = session.facts.hideout, session.facts.jackSpot
        if hideout is not None and crime is not None:
            log.info("seed %d: hideout %s, crime scene %s", seed, spot(hideout), spot(crime))
        return session

    @classmethod
    def assistPolice(cls, policePolicy: Policy | None = None, seed: int | None = None) -> "Session":
        """The person plays the police at a physical board; Jack is mirrored."""
        return cls(Seat.mirrored, Seat.human, None, policePolicy, seed)

    @classmethod
    def assistJack(cls, jackPolicy: Policy | None = None, seed: int | None = None) -> "Session":
        """The person plays Jack at a physical board; the police are mirrored."""
        return cls(Seat.human, Seat.mirrored, jackPolicy, None, seed)

    @classmethod
    def hotseat(cls) -> "Session":
        """People play both sides at the tool (the web client); the setup is random."""
        return cls(Seat.human, Seat.human)

    # ---------- where the game is ----------

    @property
    def over(self) -> bool:
        if self.game.getStatus() != GameStatus.IN_PROGRESS:
            return True
        return self.singleNight and self.facts.night > 0

    @property
    def outcome(self) -> Outcome | None:
        """How the game ended (None while it goes on)."""
        if not self.over:
            return None
        state = self.game.fsm.currentState
        if isinstance(state, GameEndState):
            return OUTCOMES[state.reason]
        return Outcome.JACK_ESCAPED_NIGHT  # a single night, and Jack got home

    @property
    def winner(self) -> Side | None:
        outcome = self.outcome
        if outcome is None:
            return None
        return Side.jack if outcome.jackWon else Side.police

    @property
    def status(self) -> GameStatus:
        return self.game.getStatus()

    @property
    def jackKnown(self) -> bool:
        """Whether the engine knows where Jack is (not when he's mirrored)."""
        return self.seats[Side.jack] != Seat.mirrored

    @property
    def phase(self) -> Phase:
        if self.over:
            return Phase.over
        state = self.game.fsm.currentState
        if isinstance(state, Hell):
            return Phase.setup
        if isinstance(state, EscapeTheNight):
            if state.declarePending:
                return Phase.jackDeclares
            return Phase.jackCoach if self.game.trackingFacade.coachInProgress() else Phase.jackMoves
        if isinstance(state, HuntingTheMonster):
            return Phase.policeMove
        if isinstance(state, CluesAndSuspicion):
            return Phase.policeSearching if state.searching else Phase.policeClues
        raise RuntimeError(f"bug: the game waits in {type(state).__name__}")

    @property
    def inSetup(self) -> bool:
        """The night waits for its setup (`setupRules`, `setup`)."""
        return self.phase == Phase.setup

    @property
    def sideToMove(self) -> Side | None:
        if self.over or self.inSetup:
            return None
        return self.view.agent_selection

    @property
    def seatToMove(self) -> Seat | None:
        side = self.sideToMove
        return self.seats[side] if side else None

    @property
    def actor(self) -> ActorType | None:
        """Who acts: Jack, or the police officer whose turn it is (None before the
        first night's setup)."""
        return self.facts.actor

    # ---------- the setup ----------

    def setupRules(self) -> Hell | None:
        """While the night waits for its setup: what the rules allow (officers'
        crossings, murder spots and count, whether the hideout is needed)."""
        state = self.game.fsm.currentState
        return state if isinstance(state, Hell) and not self.over else None

    def setup(self, setup: NightSetup) -> list[str]:
        """Enter the night's setup; returns why it's illegal (empty: applied)."""
        rules = self.setupRules()
        if rules is None:
            return ["the night isn't waiting for its setup"]
        errors = rules.setupErrors(setup)
        if not errors:
            self._process(setup)
        return errors

    # ---------- moves ----------

    def options(self) -> list[Command]:
        """The legal commands of whoever acts now (for a mirrored Jack: what he
        can be seen doing; searches and arrests still need their result)."""
        actor = self.actor
        if self.sideToMove is None or actor is None:
            return []
        return self.game.fsm.getAvailableCommands(Actor(actorType=actor))

    def play(self, cmd: Command) -> list[str]:
        """Play a command for the side to move; returns why it's refused (empty: played)."""
        if self.sideToMove is None:
            return ["nobody moves now" + (": the game is over" if self.over else ": enter the night's setup")]
        if cmd not in self.options():
            return [f"not a legal move now: {describe(cmd)}"]
        if not self.jackKnown:
            if isinstance(cmd, PoliceSearch) and cmd.clue is None:
                return ["say whether the search found a clue"]
            if isinstance(cmd, PoliceArrest) and cmd.arrested is None:
                return ["say whether the arrest caught Jack"]
        self._process(cmd)
        return []

    def answer(self, cmd: PoliceSearch | PoliceArrest) -> bool:
        """The result of a search or arrest just played against a Jack the engine
        knows, for the tool to tell a mirrored officer: whether the search found a
        clue, whether the arrest caught Jack."""
        if not self.jackKnown:
            raise ValueError("the engine doesn't know where Jack is: the board tells the result")
        if isinstance(cmd, PoliceSearch):
            return cmd.at in self.facts.publicRecord.cluesTonight
        return self.status == GameStatus.JACK_LOST

    def suggestions(self, k: int = 3) -> list[Suggestion]:
        """`suggest`, asked once per decision: asked again before the next move, it
        gives the same moves (a bot's pick included) without asking the policy."""
        key = (self.played, k)
        if self._suggestions is None or self._suggestions[0] != key:
            self._suggestions = (key, self.suggest(k))
        return self._suggestions[1]

    def suggest(self, k: int = 3) -> list[Suggestion]:
        """The policy's top moves for the side to move (a human seat with a policy)."""
        side = self.sideToMove
        if side is None or side not in self.policies or self.seats[side] != Seat.human:
            return []
        legal = self.view.legalCommands()
        ranked = self.policies[side].topActions(self.view, k, self.rng)
        return [Suggestion(legal[action], probability, describe(legal[action])) for action, probability in ranked]

    def step(self) -> Command | None:
        """One move by the policy seat to move; None if it isn't a policy's turn."""
        side = self.sideToMove
        if side is None or self.seats[side] != Seat.policy:
            return None
        legal = self.view.legalCommands()
        cmd = legal[self.policies[side].act(self.view, self.rng)]
        night, movesLeft = self.facts.night, self.facts.movesLeft
        self._process(cmd)
        trace = log.info if side == Side.jack else log.debug
        trace("night %d, %2d moves left: %s", night + 1, movesLeft, describe(cmd))
        outcome = self.outcome
        if outcome is not None:
            log.info("result: %s", outcomeLabel(outcome))
        return cmd

    def advance(self, limit: int = 10_000) -> list[Command]:
        """Let the policy seats move until someone else must act (or the game ends)."""
        played = []
        while len(played) < limit:
            cmd = self.step()
            if cmd is None:
                break
            played.append(cmd)
        return played

    # ---------- undo and redo ----------

    @property
    def played(self) -> int:
        """Commands played so far (the setups included): one per decision."""
        return len(self.history)

    @property
    def canUndo(self) -> bool:
        return bool(self.history)

    @property
    def canRedo(self) -> bool:
        return bool(self.undone)

    def undo(self) -> Command | None:
        """Take back the last command (a move, or a night's setup); returns it
        (None: nothing to take back).

        The game isn't reversed step by step: a new game replays every command
        before it, from the same seed and random states. The board, the public
        record, the police belief and the log are then exactly those of a game
        that stopped there, since the same code built them."""
        if not self.history:
            return None
        taken = self.history.pop()
        self.undone.append(taken)
        played = self.history
        self.history = []
        self._start()
        for entry in played:
            self._apply(entry)
        return taken.command

    def redo(self) -> Command | None:
        """Play the last command taken back again, as it was first played; returns
        it (None: nothing to play again). Playing any other command instead
        forgets the commands taken back."""
        if not self.undone:
            return None
        entry = self.undone.pop()
        self._apply(entry)
        return entry.command

    # ---------- helpers ----------

    def _start(self):
        """A new game, before any command: the engine draws the first night's
        random setup from the session's first random state."""
        random.setstate(self.startState)
        self.game = Game(seed=self.seed, options=self.gameOptions)
        self.facts = GameFacts(self.game)
        self.log = EventLog(self.game)
        self.view = PolicyView(self.game, Encoding(self.game.graphFacade))
        self._suggestions = None

    def _process(self, cmd: Command):
        """Play a new command: the commands taken back are forgotten. The command
        is copied, so a caller changing it afterwards changes no replay."""
        self.undone.clear()
        self._apply(PlayedCommand(copy.copy(cmd), random.getstate()))

    def _apply(self, entry: PlayedCommand):
        random.setstate(entry.randomState)
        # a setup has no actor of its own (nobody is active before night 1's)
        self.game.fsm.processCmd(entry.command, Actor(actorType=self.actor or ActorType.jack))
        self.history.append(entry)
