from dataclasses import dataclass


@dataclass(frozen=True)
class BeliefSettings:
    """The police belief's particle filter, tuned (what each knob does:
    env/components/track/belief_tracker.py's docstring). The defaults live here
    and nowhere else; no run has tuned them, so no config file names them."""

    particles: int = 2000  # imaginary Jacks per night
    goalBias: float = 2.0  # how purposefully Jack is assumed to head home
    infeasibleWeight: float = 0.05  # a step leaving the hideout out of reach, relative to one that doesn't
    wanderMix: float = 0.3  # share of steps assumed uniformly random
    supportMix: float = 0.02  # share of the belief spread over every spot Jack may be on
    hideoutFloor: float = 0.01  # share of the hideout belief kept on every spot Jack may be on
    replayFactor: int = 10  # a replayed night's particles, as a multiple of `particles`
    replayAttempts: int = 3  # replays before a filter that leaves no particle is skipped
