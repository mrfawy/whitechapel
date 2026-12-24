from whitechapel.core.game import Game
from whitechapel.core.side import Side
from whitechapel.telemetry.recorder import Recorder
from whitechapel.telemetry.trace import Trace
from whitechapel.train.env_settings import EnvSettings
from whitechapel.train.policy_mix import PolicyMix
from whitechapel.train.single_agent_env import SingleAgentEnv


class TracedSingleAgentEnv(SingleAgentEnv):
    """A learner's env whose games a recorder traces (telemetry,
    doc/telemetry.md): a PPO run's evaluation envs when its telemetry is on.
    The game, the learner and the opponent play as in any learner's env; the
    recorder only reads.

    Like `tallies`, `trace` (the rows of the games finished since) and
    `learner` (the learner's player spec in them: the evaluation's
    checkpoint) are set from the run's process before each evaluation, and
    `trace` read back after it. The opponent's player is its spec in the
    run's config (`opponentSpecs`, in the mix's order)."""

    def __init__(
        self,
        game: Game,
        side: Side,
        opponent: PolicyMix,
        settings: EnvSettings,
        opponentSpecs: tuple[str, ...],
    ):
        super().__init__(game, side, opponent, settings)
        if len(opponentSpecs) != len(opponent.members):
            raise ValueError(f"{len(opponentSpecs)} specs for a mix of {len(opponent.members)}")
        self.opponentSpecs = opponentSpecs
        self.learner = ""
        self.recorder = Recorder(self.env, game, settings.episode, self.players)
        self.moves = self.recorder

    @property
    def trace(self) -> Trace:
        return self.recorder.trace

    @trace.setter
    def trace(self, trace: Trace) -> None:
        self.recorder.trace = trace

    def players(self) -> dict[str, str]:
        """Who plays the game in progress, by side: the learner, and the opponent the mix drew."""
        return {self.side.value: self.learner, self.side.opponent.value: self.opponentSpecs[self.opponent.drawn]}
