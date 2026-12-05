"""The toy game's board: 8 nodes on a ring, with two chords so that paths
differ in length, and the rounds each episode lasts."""

from collections import deque

NODES = 8
LINKS = tuple((node, (node + 1) % NODES) for node in range(NODES)) + ((1, 5), (3, 7))
HOMES = (2, 6)  # where the runner's home may be
ROUNDS = {"short": 4, "full": 8}  # a round is a runner's move and the chaser's, runner first


def neighbours(node: int) -> tuple[int, ...]:
    return tuple(sorted({b for a, b in LINKS if a == node} | {a for a, b in LINKS if b == node}))


def _distances() -> tuple[tuple[int, ...], ...]:
    rows = []
    for start in range(NODES):
        found = {start: 0}
        queue = deque([start])
        while queue:
            node = queue.popleft()
            for other in neighbours(node):
                if other not in found:
                    found[other] = found[node] + 1
                    queue.append(other)
        rows.append(tuple(found[node] for node in range(NODES)))
    return tuple(rows)


DISTANCES = _distances()
LONGEST = max(max(row) for row in DISTANCES)
