# whitechapel-play

Play sessions: a game of Whitechapel with a seat per side (a policy, the person at the tool, or someone mirrored from a physical board), the one engine every client drives.

- `session.py` (`Session`): a game, its seats, suggestions, undo and redo; `seat.py`, `seating.py`, `seat_assignment.py`: who plays each side.
- `suggestion.py`, `event_log.py`, `labels.py`, `officer_colors.py`: what every client shows alike.

How it fits with the other packages: [architecture](../../doc/architecture.md); the client design: [Whitechapel's training doc](../env/doc/learning.md#5-clients-playing-assistants), section 5.
