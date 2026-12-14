"""The toy game's board: 8 nodes on a ring, with two chords so that paths
differ in length, and the rounds each episode lasts."""

from collections import deque

NODES = 8
LINKS = tuple((node, (node + 1) % NODES) for node in range(NODES)) + ((1, 5), (3, 7))
HOMES = (2, 6)  # where the runner's home may be
ROUNDS = {"short": 4, "full": 8}  # a round is a runner's move and the chaser's, runner first


def neighbours(node: int) -> tuple[int, ...]:
    return tuple(sorted({b for a, b in LINKS if a == node} | {a for a, b in LINKS if b == node}))


def _distancesFrom(start: int) -> tuple[int, ...]:
    """Each node's distance from `start`, by breadth-first search."""
    found = {start: 0}
    queue = deque([start])
    while queue:
        node = queue.popleft()
        for other in (n for n in neighbours(node) if n not in found):
            found[other] = found[node] + 1
            queue.append(other)
    return tuple(found[node] for node in range(NODES))


DISTANCES = tuple(_distancesFrom(start) for start in range(NODES))
LONGEST = max(max(row) for row in DISTANCES)
