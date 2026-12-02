"""Streaming pipeline tests.

Unit tests use in-memory fakes for Kafka. Integration tests talk to a real
Postgres / Kafka and run only when these are set (CI sets them):
    REVIEWPULSE_TEST_PG     e.g. postgresql://postgres:postgres@localhost:5432/postgres
    REVIEWPULSE_TEST_KAFKA  e.g. localhost:9092
"""

import json
import os
import uuid
from collections import namedtuple

import pytest

from reviewpulse import stream
from reviewpulse.store import ReviewStore, open_store

Record = namedtuple("Record", "key value offset")


def review(i, rating=4, version="1.0", content="fine"):
    return {"review_id": f"r{i}", "app_id": "app", "country": "us", "author": "a",
            "version": version, "rating": rating, "title": "t", "content": content,
            "updated": "", "vote_sum": 0, "vote_count": 0}


class FakeProducer:
    def __init__(self):
        self.sent, self.flushed = [], 0

    def send(self, topic, key=None, value=None, headers=None):
        self.sent.append((topic, key, value, headers))

    def flush(self):
        self.flushed += 1


class FakeConsumer:
    """Replays a list of polls; tracks commits like a Kafka consumer group."""

    def __init__(self, polls):
        self.polls = list(polls)
        self.commits = 0

    def poll(self, timeout_ms=0, max_records=500):
        return {"tp0": self.polls.pop(0)} if self.polls else {}

    def commit(self):
        self.commits += 1


def recs(*reviews):
    return [Record(stream.message_key(r), stream.encode(r), i) for i, r in enumerate(reviews)]


class FailingStore:
    def upsert(self, rows):
        raise ConnectionError("database down")


# --------------------------------------------------------------- unit tests -- #
def test_publish_keys_by_review_and_flushes():
    p = FakeProducer()
    assert stream.publish(p, [review(1), review(2)], topic="reviews") == 2
    assert [s[1] for s in p.sent] == [b"app:us:r1", b"app:us:r2"]
    assert json.loads(p.sent[0][2])["review_id"] == "r1"
    assert p.flushed == 1


@pytest.mark.parametrize("bad", [
    b"not json",
    b"[1, 2]",
    json.dumps({"review_id": "x"}).encode(),                  # missing fields
    stream.encode(review(1, rating=9)),                       # out of range
    stream.encode({**review(1), "rating": "five"}),           # not an int
    stream.encode({**review(1), "review_id": " "}),           # empty key field
])
def test_decode_rejects_malformed_messages(bad):
    with pytest.raises(ValueError):
        stream.decode(bad)


def test_consume_writes_valid_and_dead_letters_bad(tmp_path):
    store = ReviewStore(tmp_path / "s.db")
    bad = Record(b"k", b"{oops", 2)
    consumer = FakeConsumer([recs(review(1), review(2)) + [bad]])
    dlq = FakeProducer()
    res = stream.consume_batch(consumer, store, dlq)
    assert res == {"polled": 3, "written": 2, "dead_lettered": 1}
    assert store.count() == 2
    assert dlq.sent[0][0] == stream.DLQ_TOPIC and dlq.sent[0][2] == b"{oops"
    assert consumer.commits == 1


def test_offsets_not_committed_when_store_write_fails():
    consumer = FakeConsumer([recs(review(1))])
    with pytest.raises(ConnectionError):
        stream.consume_batch(consumer, FailingStore())
    assert consumer.commits == 0  # Kafka will redeliver this batch


def test_redelivery_is_idempotent(tmp_path):
    """At-least-once delivery + idempotent upsert = no duplicate rows."""
    store = ReviewStore(tmp_path / "s.db")
    batch = recs(review(1), review(2))
    stream.run_consumer(FakeConsumer([batch, batch, batch]), store, max_batches=3)
    assert store.count() == 2


def test_latest_message_for_a_review_wins(tmp_path):
    store = ReviewStore(tmp_path / "s.db")
    consumer = FakeConsumer([recs(review(1, rating=5), review(1, rating=1))])
    stream.consume_batch(consumer, store)
    assert store.load("app")["rating"].tolist() == [1]


def test_run_consumer_stops_when_idle(tmp_path):
    store = ReviewStore(tmp_path / "s.db")
    totals = stream.run_consumer(FakeConsumer([recs(review(1))]), store,
                                 idle_batches_to_stop=2)
    assert totals["written"] == 1 and totals["batches"] == 3


def test_open_store_picks_backend(tmp_path, monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    assert isinstance(open_store(str(tmp_path / "x.db")), ReviewStore)
    assert isinstance(open_store(f"sqlite:///{tmp_path / 'y.db'}"), ReviewStore)


def test_cli_ingest_from_file(tmp_path, monkeypatch, capsys):
    from reviewpulse import cli

    monkeypatch.setenv("DATABASE_URL", str(tmp_path / "cli.db"))
    cli.main(["ingest", "--from-file", "data/sample_reviews.json"])
    cli.main(["count", "--app", "demo"])
    out = capsys.readouterr().out
    assert out.strip().splitlines()[-1] == "595"


# -------------------------------------------------------- integration tests -- #
PG = os.getenv("REVIEWPULSE_TEST_PG")
KAFKA = os.getenv("REVIEWPULSE_TEST_KAFKA")


@pytest.mark.skipif(not PG, reason="set REVIEWPULSE_TEST_PG to run against Postgres")
def test_postgres_store_upsert_and_load():
    store = open_store(PG)
    app = f"pg-{uuid.uuid4().hex[:8]}"
    rows = [{**review(i), "app_id": app} for i in range(3)]
    assert store.upsert(rows) == 3
    assert store.upsert([{**rows[0], "rating": 1}]) == 1  # edit, not a new row
    df = store.load(app)
    assert len(df) == 3 and store.count(app) == 3
    assert df.set_index("review_id").loc["r0", "rating"] == 1
    assert store.load(app, "gb").empty


@pytest.mark.skipif(not PG, reason="set REVIEWPULSE_TEST_PG to run against Postgres")
def test_postgres_batch_is_atomic():
    store = open_store(PG)
    app = f"pg-{uuid.uuid4().hex[:8]}"
    rows = [{**review(1), "app_id": app}, {**review(2), "app_id": app, "rating": 7}]
    with pytest.raises(Exception):
        store.upsert(rows)  # CHECK constraint fails on the 2nd row
    assert store.count(app) == 0  # 1st row rolled back too


@pytest.mark.skipif(not (PG and KAFKA), reason="needs real Postgres and Kafka")
def test_end_to_end_kafka_to_postgres(monkeypatch):
    monkeypatch.setenv("KAFKA_BOOTSTRAP_SERVERS", KAFKA)
    topic = f"reviews-{uuid.uuid4().hex[:8]}"
    app = f"e2e-{uuid.uuid4().hex[:8]}"
    rows = [{**review(i), "app_id": app} for i in range(20)]

    producer = stream.make_producer()
    stream.publish(producer, rows + rows, topic=topic)  # every message sent twice
    producer.send(topic, key=b"bad", value=b"garbage")
    producer.flush()

    store = open_store(PG)
    consumer = stream.make_consumer(topic, group_id=f"g-{uuid.uuid4().hex[:6]}")
    totals = stream.run_consumer(consumer, store, max_batches=60, idle_batches_to_stop=15)
    consumer.close()
    producer.close()
    assert totals["dead_lettered"] == 1
    assert store.count(app) == 20  # duplicates collapsed by the upsert
