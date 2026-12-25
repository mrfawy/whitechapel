from enum import Enum


class JobState(str, Enum):
    """Where a job is in its life: waiting (to be claimed), running (claimed by
    one runner), done (with what it produced), failed (its error kept). A
    released job goes from running back to waiting. Saved by name: the names
    stay."""

    waiting = "waiting"
    running = "running"
    done = "done"
    failed = "failed"
