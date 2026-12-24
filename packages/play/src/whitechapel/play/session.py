import copy
import logging
import random

from whitechapel.env.commands.command import Command
from whitechapel.env.commands.game_commands import NightSetup
from whitechapel.env.commands.police_commands import PoliceArrest, PoliceSearch
from whitechapel.env.components.track.actor import Actor
from whitechapel.env.components.track.actor_type import ActorType
from whitechapel.env.engine import Engine
from whitechapel.env.fsm.game_end import GameEnd
from whitechapel.env.fsm.game_mode import GameMode
from whitechapel.env.fsm.hell import Hell
from whitechapel.env.fsm.turn_phase import TurnPhase
from whitechapel.env.rl.encoding import Encoding
from whitechapel.env.rl.outcome import Outcome
from whitechapel.env.rl.side import Side
from whitechapel.env.rl.turn_view import TurnView
from whitechapel.play.event_log import EventLog
from whitechapel.play.game_facts import GameFacts
from whitechapel.play.labels import describe, outcomeLabel, spot
from whitechapel.play.seat import Seat
from whitechapel.play.seating import Seating
from whitechapel.play.suggestion import Suggestion

log = logging.getLogger(__name__)

SEEDS = 10_000  # a drawn seed is below it: short enough to type back in (`make play ARGS="--seed 3"`)
TRACE_LEVELS = {Side.jack: logging.INFO, Side.police: logging.DEBUG}  # five officers move per Jack move


class Session:
    """A game with a seat per side (doc/rl-review.md R12): the engine every
    client drives, whatever draws it.

    - A **policy** seat moves by itself (`step`, `advance`).
    - A **human** seat plays its own moves (`play`) and may ask its policy for
      suggestions (`suggest`).
    - A **mirrored** seat is played outside the tool; the person at the tool
      enters its public moves (`play`). A mirrored Jack's position stays unknown
      (`GameMode.reportedJack`), and with any mirrored seat each night's setup
      is entered too (`setup`), as it happens at the physical board.

    Who sits where is the session's `seating` (Seating: `watch`,
    `assistPolice`, `assistJack`, `hotseat`).

    A client reads the game through the session only: where it is (`phase`,
    `sideToMove`, `actor`), the facts on the table (`facts`), the running log
    (`log`), and what the policy suggests (`suggestions`).

    The policies are made by the caller (`agents.makePolicy`: a bot by name, or
    a checkpoint), so a session needs no torch of its own. singleNight: the
    session is over when the first night ends (Jack getting home wins), as in
    the first training stage.

    Without a seed, one is drawn (below SEEDS, short enough to type back in);
    the seatings' policies and the seed are logged at the start of every game,
    so any game can be played again.

    Every command played is recorded (`history`), so a move can be taken back
    (`undo`) and played again (`redo`): to correct a move mis-entered from the
    board, or to step back and forth through a game to study it. Each move is
    also kept as a decision in the encoding's terms (`decisions`: the side and
    its action id, as TurnView and the RL env number them), so a game the
    engine played as the env plays (no mirrored seat) can be traced and
    replayed through the env (the client's recording, doc/telemetry.md).

    The policies' decisions are logged (at INFO, the police's at DEBUG): a
    watched game's trace.
    """

    def __init__(self, seating: Seating, seed: int | None = None, *, singleNight: bool = False):
        self.seating = seating
        # a seed always, even when none is given: the belief tracker draws from it, and undo replays the game
        self.seed = seed if seed is not None else random.randrange(SEEDS)
        self.history: list[Command] = []  # the commands played, in order (the setups included)
        self.undone: list[Command] = []  # the commands taken back, the next to play again last
        self._start()
        self.singleNight = singleNight
        self.rng = random.Random(self.seed)  # the policies draw from the session's seed too
        self.policies = seating.policies
        for policy in self.policies.values():
            policy.startEpisode(self.rng)
        self._logStart()

    # ---------- where the game is ----------

    @property
    def over(self) -> bool:
        if self.game.end() is not None:
            return True
        return self.singleNight and self.facts.night > 0

    @property
    def outcome(self) -> Outcome | None:
        """How the game ended (None while it goes on)."""
        if not self.over:
            return None
        return Outcome.of(self.game.end())

    @property
    def phase(self) -> TurnPhase:
        return TurnPhase.over if self.over else self.game.phase()

    @property
    def sideToMove(self) -> Side | None:
        if self.over or self.phase == TurnPhase.setup:
            return None
        return self.view.sideToMove()

    @property
    def seatToMove(self) -> Seat | None:
        side = self.sideToMove
        return self.seating.seat(side) if side else None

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

    def play(self, command: Command) -> list[str]:
        """Play a command for the side to move; returns why it's refused (empty: played)."""
        if self.sideToMove is None:
            return ["nobody moves now" + (": the game is over" if self.over else ": enter the night's setup")]
        if command not in self.options():
            return [f"not a legal move now: {describe(command)}"]
        if not self.seating.jackKnown:
            if isinstance(command, PoliceSearch) and command.clue is None:
                return ["say whether the search found a clue"]
            if isinstance(command, PoliceArrest) and command.arrested is None:
                return ["say whether the arrest caught Jack"]
        self._process(command)
        return []

    def answer(self, command: PoliceSearch | PoliceArrest) -> bool:
        """The result of a search or arrest just played against a Jack the engine
        knows, for the tool to tell a mirrored officer: whether the search found a
        clue, whether the arrest caught Jack."""
        if not self.seating.jackKnown:
            raise ValueError("the engine doesn't know where Jack is: the board tells the result")
        if isinstance(command, PoliceSearch):
            return command.at in self.facts.publicRecord.cluesTonight
        return self.game.end() is GameEnd.jackArrested

    def suggestions(self, k: int = 3) -> list[Suggestion]:
        """`suggest`, asked once per decision: asked again before the next move, it
        gives the same moves (a bot's pick included) without asking the policy."""
        key = (self.played, k)
        if self._suggestions is None or self._suggestions[0] != key:
            self._suggestions = (key, self._rank(k))
        return self._suggestions[1]

    def _rank(self, k: int) -> list[Suggestion]:
        """The policy's top moves for the side to move (a human seat with a policy)."""
        side = self.sideToMove
        if side is None or side not in self.policies or self.seating.seat(side) != Seat.human:
            return []
        legal = self.view.legalCommands()
        ranked = self.policies[side].topActions(self.view, k, self.rng)
        return [Suggestion(legal[action], probability, describe(legal[action])) for action, probability in ranked]

    def step(self) -> Command | None:
        """One move by the policy seat to move; None if it isn't a policy's turn."""
        side = self.sideToMove
        if side is None or self.seating.seat(side) != Seat.policy:
            return None
        legal = self.view.legalCommands()
        command = legal[self.policies[side].act(self.view, self.rng)]
        night, movesLeft = self.facts.night, self.facts.movesLeft
        self._process(command)
        log.log(TRACE_LEVELS[side], "night %d, %2d moves left: %s", night + 1, movesLeft, describe(command))
        outcome = self.outcome
        if outcome is not None:
            log.info("result: %s", outcomeLabel(outcome))
        return command

    def advance(self, limit: int = 10_000) -> list[Command]:
        """Let the policy seats move until someone else must act (or the game ends)."""
        played = []
        while len(played) < limit:
            command = self.step()
            if command is None:
                break
            played.append(command)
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

        The game isn't reversed step by step: a new game from the same seed
        replays every command before it. The game draws only from its own
        generator, in an order the commands decide, so the board, the public
        record, the police belief and the log are exactly those of a game that
        stopped there."""
        if not self.history:
            return None
        taken = self.history.pop()
        self.undone.append(taken)
        played = self.history
        self.history = []
        self._start()
        for command in played:
            self._apply(command)
        return taken

    def redo(self) -> Command | None:
        """Play the last command taken back again, as it was first played; returns
        it (None: nothing to play again). Playing any other command instead
        forgets the commands taken back."""
        if not self.undone:
            return None
        command = self.undone.pop()
        self._apply(command)
        return command

    # ---------- helpers ----------

    def _start(self):
        """A new game from the session's seed, before any command."""
        self.game = Engine(seed=self.seed, mode=self.seating.mode)
        self.facts = GameFacts(self.game)
        self.log = EventLog(self.game)
        self.view = TurnView(self.game, Encoding(self.game.graphFacade))
        # each move so far in the encoding's terms: the side and its action id (None with a mirrored seat)
        self.decisions: list[tuple[Side, int | None]] = []
        self._suggestions: tuple[tuple[int, int], list[Suggestion]] | None = None  # (played, k), the suggestions

    def _logStart(self) -> None:
        """The game's seatings and seed, and a simulated night's hideout and crime scene."""
        for side, policy in self.policies.items():
            log.info("%s: %s", side.value, policy.label)
        hideout, crime = self.facts.hideout, self.facts.jackSpot
        if hideout is not None and crime is not None:
            log.info("seed %d: hideout %s, crime scene %s", self.seed, spot(hideout), spot(crime))
        else:
            log.info("seed %d", self.seed)

    def _process(self, command: Command):
        """Play a new command: the commands taken back are forgotten. The command
        is copied, so a caller changing it afterwards changes no replay."""
        self.undone.clear()
        self._apply(copy.copy(command))

    def _apply(self, command: Command):
        side = self.sideToMove  # None: a night's setup, no decision
        if side is not None:
            self.decisions.append((side, self._actionOf(command)))
        # a setup has no actor of its own (nobody is active before night 1's)
        self.game.fsm.processCmd(command, Actor(actorType=self.actor or ActorType.jack))
        self.history.append(command)

    def _actionOf(self, command: Command) -> int | None:
        """The command's action id among the side to move's legal ones (TurnView's);
        None in a game with a mirrored seat (its moves are reported, not the encoding's)."""
        if self.seating.mode != GameMode.simulated:
            return None
        return next((action for action, legal in self.view.legalCommands().items() if legal == command), None)
