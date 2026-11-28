"""The league's registry: one sqlite file of players, matches and generations.

Every write is a transaction, so a crash leaves the file consistent and the
league resumes from it (doc/rl-review.md R6.3).
"""

import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from rl.common import Side

SCHEMA = """
CREATE TABLE IF NOT EXISTS players (
    id       INTEGER PRIMARY KEY,
    side     TEXT NOT NULL,            -- jack | police
    kind     TEXT NOT NULL,            -- bot | network
    name     TEXT NOT NULL,            -- a bot's policy name, or the training run
    path     TEXT,                     -- checkpoint (networks only)
    parent   INTEGER REFERENCES players(id),
    rating   REAL NOT NULL,
    games    INTEGER NOT NULL DEFAULT 0,
    active   INTEGER NOT NULL DEFAULT 1,  -- 0 once pruned from the pool
    created  TEXT NOT NULL,
    UNIQUE (side, name)                -- "random" plays both sides
);
CREATE TABLE IF NOT EXISTS matches (
    id        INTEGER PRIMARY KEY,
    jack      INTEGER NOT NULL REFERENCES players(id),
    police    INTEGER NOT NULL REFERENCES players(id),
    games     INTEGER NOT NULL,
    jack_wins INTEGER NOT NULL,
    arrests   INTEGER NOT NULL,
    seed      INTEGER NOT NULL,
    created   TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS generations (
    id        INTEGER PRIMARY KEY,
    side      TEXT NOT NULL,                          -- the learner's side
    parent    INTEGER NOT NULL REFERENCES players(id), -- where training started
    candidate INTEGER REFERENCES players(id),         -- the trained network, once rated
    run       TEXT,                                   -- training run (TensorBoard name)
    train_rate REAL,                                  -- best win rate against the mix
    accepted  INTEGER,                                -- 1 joined the pool, 0 rejected
    started   TEXT NOT NULL,
    finished  TEXT                                    -- NULL: interrupted
);
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


@dataclass
class Player:
    id: int
    side: Side
    kind: str
    name: str
    path: Optional[str]
    parent: Optional[int]
    rating: float
    games: int
    active: bool

    @property
    def spec(self) -> str:
        """What rl.policies.make takes: a bot name or a checkpoint path."""
        return self.path if self.kind == "network" else self.name


class Registry:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path)
        self.db.row_factory = sqlite3.Row
        with self.db:
            self.db.executescript(SCHEMA)

    def close(self):
        self.db.close()

    # ---------- players ----------

    def _player(self, row) -> Player:
        return Player(row["id"], Side(row["side"]), row["kind"], row["name"], row["path"],
                      row["parent"], row["rating"], row["games"], bool(row["active"]))

    def addPlayer(self, side: Side, kind: str, name: str, rating: float,
                  path: Optional[str] = None, parent: Optional[int] = None) -> Player:
        with self.db:
            cur = self.db.execute(
                "INSERT INTO players (side, kind, name, path, parent, rating, created) VALUES (?,?,?,?,?,?,?)",
                (Side(side).value, kind, name, path, parent, rating, now()),
            )
        return self.player(cur.lastrowid)

    def player(self, id: int) -> Player:
        return self._player(self.db.execute("SELECT * FROM players WHERE id = ?", (id,)).fetchone())

    def players(self, side: Optional[Side] = None, activeOnly: bool = True) -> List[Player]:
        sql, args = "SELECT * FROM players WHERE 1", []
        if side is not None:
            sql += " AND side = ?"
            args.append(Side(side).value)
        if activeOnly:
            sql += " AND active = 1"
        return [self._player(r) for r in self.db.execute(sql + " ORDER BY id", args)]

    def best(self, side: Side, kind: str = "network") -> Optional[Player]:
        row = self.db.execute(
            "SELECT * FROM players WHERE side = ? AND kind = ? AND active = 1 ORDER BY rating DESC, id LIMIT 1",
            (Side(side).value, kind),
        ).fetchone()
        return self._player(row) if row else None

    def setRating(self, id: int, rating: float, addGames: int = 0):
        with self.db:
            self.db.execute("UPDATE players SET rating = ?, games = games + ? WHERE id = ?", (rating, addGames, id))

    def retire(self, id: int):
        with self.db:
            self.db.execute("UPDATE players SET active = 0 WHERE id = ?", (id,))

    # ---------- matches ----------

    def addMatch(self, jack: int, police: int, games: int, jackWins: int, arrests: int, seed: int):
        with self.db:
            self.db.execute(
                "INSERT INTO matches (jack, police, games, jack_wins, arrests, seed, created) VALUES (?,?,?,?,?,?,?)",
                (jack, police, games, jackWins, arrests, seed, now()),
            )

    def matchCount(self) -> int:
        return self.db.execute("SELECT COUNT(*) FROM matches").fetchone()[0]

    def hasMatch(self, jack: int, police: int) -> bool:
        return self.db.execute("SELECT 1 FROM matches WHERE jack = ? AND police = ? LIMIT 1",
                               (jack, police)).fetchone() is not None

    def recordMatches(self, results):
        """Matches and their rating updates, all in one transaction:
        results = [(jack, police, games, jackWins, arrests, seed, jackRating, policeRating)]."""
        with self.db:
            for jack, police, games, jackWins, arrests, seed, rj, rp in results:
                self.db.execute(
                    "INSERT INTO matches (jack, police, games, jack_wins, arrests, seed, created) VALUES (?,?,?,?,?,?,?)",
                    (jack, police, games, jackWins, arrests, seed, now()),
                )
                self.db.execute("UPDATE players SET rating = ?, games = games + ? WHERE id = ?", (rj, games, jack))
                self.db.execute("UPDATE players SET rating = ?, games = games + ? WHERE id = ?", (rp, games, police))

    # ---------- meta ----------

    def flag(self, key: str) -> bool:
        return self.db.execute("SELECT 1 FROM meta WHERE key = ?", (key,)).fetchone() is not None

    def setFlag(self, key: str):
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, '1')", (key,))

    # ---------- generations ----------

    def startGeneration(self, side: Side, parent: int) -> int:
        with self.db:
            cur = self.db.execute("INSERT INTO generations (side, parent, started) VALUES (?,?,?)",
                                  (Side(side).value, parent, now()))
        return cur.lastrowid

    def setCandidate(self, id: int, candidate: int):
        """Record the candidate as soon as it exists, so a crash can retire it."""
        with self.db:
            self.db.execute("UPDATE generations SET candidate = ? WHERE id = ?", (candidate, id))

    def finishGeneration(self, id: int, run: str, trainRate: float, candidate: Optional[int], accepted: bool):
        with self.db:
            self.db.execute(
                "UPDATE generations SET run = ?, train_rate = ?, candidate = ?, accepted = ?, finished = ? WHERE id = ?",
                (run, trainRate, candidate, int(accepted), now(), id),
            )

    def abandonUnfinished(self) -> int:
        """Generations a crash interrupted: mark them finished and rejected, and
        retire their candidates (a half-rated network must not stay in the pool)."""
        with self.db:
            self.db.execute("UPDATE players SET active = 0 WHERE id IN "
                            "(SELECT candidate FROM generations WHERE finished IS NULL AND candidate IS NOT NULL)")
            cur = self.db.execute("UPDATE generations SET accepted = 0, finished = ? WHERE finished IS NULL", (now(),))
        return cur.rowcount

    def generations(self) -> List[sqlite3.Row]:
        return list(self.db.execute("SELECT * FROM generations ORDER BY id"))

    def lastLearnerSide(self) -> Optional[Side]:
        """The side of the last completed generation (an interrupted one doesn't
        count, so that side gets its turn again)."""
        row = self.db.execute("SELECT side FROM generations WHERE run IS NOT NULL ORDER BY id DESC LIMIT 1").fetchone()
        return Side(row["side"]) if row else None
