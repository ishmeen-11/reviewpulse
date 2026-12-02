"""Review storage: SQLite for local runs, PostgreSQL for the deployed stack.

Both backends expose the same interface (upsert / load / count / close), so the
rest of the code never knows which one it is talking to. `open_store()` picks
one from a URL:

    open_store("reviewpulse.db")                          -> SQLite file
    open_store("postgresql://user:pw@host:5432/reviews")  -> PostgreSQL

Upserts are idempotent: the primary key is (review_id, app_id, country), so
re-ingesting the same review (a re-run, or a Kafka message delivered twice)
updates the row instead of duplicating it.
"""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Iterable, Protocol

import pandas as pd

from .ingest import Review

COLUMNS = ["review_id", "app_id", "country", "author", "version", "rating",
           "title", "content", "updated", "vote_sum", "vote_count"]
KEY = ("review_id", "app_id", "country")

SCHEMA = """
CREATE TABLE IF NOT EXISTS reviews (
    review_id  TEXT NOT NULL,
    app_id     TEXT NOT NULL,
    country    TEXT NOT NULL,
    author     TEXT,
    version    TEXT,
    rating     INTEGER NOT NULL CHECK (rating BETWEEN 1 AND 5),
    title      TEXT,
    content    TEXT,
    updated    TEXT,
    vote_sum   INTEGER DEFAULT 0,
    vote_count INTEGER DEFAULT 0,
    PRIMARY KEY (review_id, app_id, country)
);
CREATE INDEX IF NOT EXISTS idx_app_version ON reviews (app_id, version);
"""


def _rows(reviews: Iterable[Review | dict]) -> list[tuple]:
    out = []
    for r in reviews:
        d = r.to_dict() if isinstance(r, Review) else r
        out.append(tuple(d[c] for c in COLUMNS))
    return out


class Store(Protocol):
    def upsert(self, reviews: Iterable[Review | dict]) -> int: ...
    def load(self, app_id: str, country: str | None = None) -> pd.DataFrame: ...
    def count(self, app_id: str | None = None) -> int: ...
    def close(self) -> None: ...


class ReviewStore:
    """SQLite backend (default for local runs and tests)."""

    def __init__(self, path: str | Path = "reviewpulse.db"):
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.conn.executescript(SCHEMA)

    def upsert(self, reviews: Iterable[Review | dict]) -> int:
        """Insert new reviews and update edited ones. Returns rows written."""
        rows = _rows(reviews)
        with self.conn:
            self.conn.executemany(
                f"INSERT OR REPLACE INTO reviews ({','.join(COLUMNS)}) "
                f"VALUES ({','.join('?' * len(COLUMNS))})", rows)
        return len(rows)

    def load(self, app_id: str, country: str | None = None) -> pd.DataFrame:
        q = "SELECT * FROM reviews WHERE app_id = ?"
        params: list = [str(app_id)]
        if country:
            q += " AND country = ?"
            params.append(country)
        return pd.read_sql_query(q, self.conn, params=params)

    def count(self, app_id: str | None = None) -> int:
        if app_id is None:
            return self.conn.execute("SELECT COUNT(*) FROM reviews").fetchone()[0]
        return self.conn.execute("SELECT COUNT(*) FROM reviews WHERE app_id = ?",
                                 (str(app_id),)).fetchone()[0]

    def close(self) -> None:
        self.conn.close()


SQLiteStore = ReviewStore


class PostgresStore:
    """PostgreSQL backend, used by the Docker / Kubernetes deployment.

    Uses INSERT ... ON CONFLICT DO UPDATE (a true upsert) inside one
    transaction per batch, so a batch is either fully written or not at all.
    That matters for the Kafka consumer: it only commits its offsets after
    the batch transaction commits.
    """

    def __init__(self, url: str):
        import psycopg  # imported lazily so SQLite users don't need it

        self.conn = psycopg.connect(url)
        with self.conn.transaction():
            self.conn.execute(SCHEMA)

    def upsert(self, reviews: Iterable[Review | dict]) -> int:
        rows = _rows(reviews)
        if not rows:
            return 0
        updates = ", ".join(f"{c} = EXCLUDED.{c}" for c in COLUMNS if c not in KEY)
        sql = (f"INSERT INTO reviews ({','.join(COLUMNS)}) "
               f"VALUES ({','.join(['%s'] * len(COLUMNS))}) "
               f"ON CONFLICT ({','.join(KEY)}) DO UPDATE SET {updates}")
        with self.conn.transaction():
            with self.conn.cursor() as cur:
                cur.executemany(sql, rows)
        return len(rows)

    def load(self, app_id: str, country: str | None = None) -> pd.DataFrame:
        q = "SELECT * FROM reviews WHERE app_id = %s"
        params: list = [str(app_id)]
        if country:
            q += " AND country = %s"
            params.append(country)
        with self.conn.cursor() as cur:
            cur.execute(q, params)
            cols = [d.name for d in cur.description]
            data = cur.fetchall()
        self.conn.commit()
        return pd.DataFrame(data, columns=cols)

    def count(self, app_id: str | None = None) -> int:
        with self.conn.cursor() as cur:
            if app_id is None:
                cur.execute("SELECT COUNT(*) FROM reviews")
            else:
                cur.execute("SELECT COUNT(*) FROM reviews WHERE app_id = %s", (str(app_id),))
            n = cur.fetchone()[0]
        self.conn.commit()
        return n

    def close(self) -> None:
        self.conn.close()


def open_store(url: str | None = None):
    """Open the store named by `url`, or by $DATABASE_URL, or a local SQLite file."""
    url = url or os.getenv("DATABASE_URL") or os.getenv("REVIEWPULSE_DB", "reviewpulse.db")
    if url.startswith(("postgres://", "postgresql://")):
        return PostgresStore(url)
    if url.startswith("sqlite:///"):
        url = url[len("sqlite:///"):]
    return ReviewStore(url)
