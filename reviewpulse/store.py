"""SQLite storage so reviews accumulate across runs instead of being refetched."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

from .ingest import Review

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


class ReviewStore:
    def __init__(self, path: str | Path = "reviewpulse.db"):
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.conn.executescript(SCHEMA)

    def upsert(self, reviews: list[Review]) -> int:
        """Insert new reviews and update edited ones. Returns rows written."""
        rows = [tuple(r.to_dict().values()) for r in reviews]
        with self.conn:
            self.conn.executemany(
                "INSERT OR REPLACE INTO reviews VALUES (?,?,?,?,?,?,?,?,?,?,?)", rows
            )
        return len(rows)

    def load(self, app_id: str, country: str | None = None) -> pd.DataFrame:
        q = "SELECT * FROM reviews WHERE app_id = ?"
        params: list = [str(app_id)]
        if country:
            q += " AND country = ?"
            params.append(country)
        return pd.read_sql_query(q, self.conn, params=params)

    def close(self) -> None:
        self.conn.close()
