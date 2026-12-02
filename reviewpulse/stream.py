"""Kafka streaming ingest: a producer publishes reviews, a consumer writes them to the store.

    App Store RSS ──► producer ──► Kafka topic "reviews" ──► consumer ──► Postgres
                                                  │
                                bad messages ──► "reviews.dlq"

Why a stream instead of calling the store directly?
  * Ingest and storage are decoupled: the scheduled fetcher (a Kubernetes CronJob)
    finishes in seconds even if the database is slow or down; Kafka buffers.
  * Several consumers in one consumer group split the topic's partitions, so
    writing scales out by adding replicas.

Delivery guarantees
  * Producer: acks="all" + retries, so a message is only "sent" once the broker
    has it durably.
  * Consumer: auto-commit is OFF. It writes a whole batch in one database
    transaction and commits its Kafka offsets only after that transaction
    succeeds. If the pod dies in between, Kafka redelivers the batch
    (at-least-once). Because the store's upsert is idempotent (primary key
    review_id + app_id + country), a redelivered message overwrites the same
    row, so the end state is the same as exactly-once.
  * Poison messages (bad JSON, missing fields, rating outside 1-5) go to a
    dead-letter topic instead of crashing the consumer or blocking the partition.

The functions take producer/consumer objects as arguments so they can be unit
tested with fakes; `make_producer` / `make_consumer` build the real kafka-python ones.
"""

from __future__ import annotations

import json
import logging
import os
import signal
from dataclasses import fields
from typing import Iterable

from .ingest import Review

log = logging.getLogger("reviewpulse.stream")

TOPIC = os.getenv("KAFKA_TOPIC", "reviews")
DLQ_TOPIC = os.getenv("KAFKA_DLQ_TOPIC", "reviews.dlq")
GROUP_ID = os.getenv("KAFKA_GROUP_ID", "reviewpulse-writer")
REQUIRED = [f.name for f in fields(Review)]


# ----------------------------------------------------------------- messages -- #
def message_key(review: Review | dict) -> bytes:
    """Messages for the same review share a key -> same partition -> kept in order."""
    d = review.to_dict() if isinstance(review, Review) else review
    return f"{d['app_id']}:{d['country']}:{d['review_id']}".encode()


def encode(review: Review | dict) -> bytes:
    d = review.to_dict() if isinstance(review, Review) else review
    return json.dumps(d, ensure_ascii=False).encode()


def decode(value: bytes) -> dict:
    """Parse and validate one message. Raises ValueError if it's malformed."""
    try:
        d = json.loads(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"not JSON: {exc}") from None
    if not isinstance(d, dict):
        raise ValueError("message is not a JSON object")
    missing = [k for k in REQUIRED if k not in d]
    if missing:
        raise ValueError(f"missing fields: {missing}")
    try:
        d["rating"] = int(d["rating"])
        d["vote_sum"] = int(d.get("vote_sum") or 0)
        d["vote_count"] = int(d.get("vote_count") or 0)
    except (TypeError, ValueError):
        raise ValueError("rating/vote fields must be integers") from None
    if not 1 <= d["rating"] <= 5:
        raise ValueError(f"rating out of range: {d['rating']}")
    for k in ("review_id", "app_id", "country"):
        if not str(d[k]).strip():
            raise ValueError(f"empty {k}")
        d[k] = str(d[k])
    return {k: d[k] for k in REQUIRED}


# ----------------------------------------------------------------- producer -- #
def publish(producer, reviews: Iterable[Review | dict], topic: str = TOPIC) -> int:
    n = 0
    for r in reviews:
        producer.send(topic, key=message_key(r), value=encode(r))
        n += 1
    producer.flush()  # block until the broker has acknowledged everything
    return n


# ----------------------------------------------------------------- consumer -- #
def consume_batch(consumer, store, dlq_producer=None, max_records: int = 500,
                  timeout_ms: int = 1000, dlq_topic: str = DLQ_TOPIC) -> dict:
    """Poll once, write the valid messages in one transaction, then commit offsets.

    Returns counts: {"polled", "written", "dead_lettered"}.
    If the store write raises, offsets are NOT committed and the exception
    propagates, so the batch is redelivered after a restart.
    """
    polled = consumer.poll(timeout_ms=timeout_ms, max_records=max_records)
    records = [rec for batch in polled.values() for rec in batch]
    if not records:
        return {"polled": 0, "written": 0, "dead_lettered": 0}

    good, bad = [], 0
    for rec in records:
        try:
            good.append(decode(rec.value))
        except ValueError as exc:
            bad += 1
            log.warning("dead-lettering offset %s: %s", getattr(rec, "offset", "?"), exc)
            if dlq_producer is not None:
                dlq_producer.send(dlq_topic, key=rec.key, value=rec.value,
                                  headers=[("error", str(exc).encode())])
    if dlq_producer is not None and bad:
        dlq_producer.flush()

    # Later messages for the same review win (they're in partition order).
    latest = {(d["review_id"], d["app_id"], d["country"]): d for d in good}
    written = store.upsert(list(latest.values())) if latest else 0
    consumer.commit()  # only reached if the write succeeded
    return {"polled": len(records), "written": written, "dead_lettered": bad}


def run_consumer(consumer, store, dlq_producer=None, max_batches: int | None = None,
                 idle_batches_to_stop: int | None = None) -> dict:
    """Consume until stopped (SIGTERM from Kubernetes), or until a limit is hit."""
    stop = {"flag": False}

    def _stop(*_):
        stop["flag"] = True
        log.info("shutdown requested; finishing current batch")

    try:
        signal.signal(signal.SIGTERM, _stop)
    except ValueError:  # not in the main thread (e.g. tests)
        pass

    totals = {"polled": 0, "written": 0, "dead_lettered": 0, "batches": 0}
    idle = 0
    while not stop["flag"]:
        res = consume_batch(consumer, store, dlq_producer)
        totals["batches"] += 1
        for k in ("polled", "written", "dead_lettered"):
            totals[k] += res[k]
        if res["polled"]:
            log.info("batch: %s", res)
            idle = 0
        else:
            idle += 1
        if max_batches is not None and totals["batches"] >= max_batches:
            break
        if idle_batches_to_stop is not None and idle >= idle_batches_to_stop:
            break
    return totals


# ------------------------------------------------------- real Kafka clients -- #
def bootstrap_servers() -> list[str]:
    return os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092").split(",")


def make_producer():
    from kafka import KafkaProducer

    return KafkaProducer(bootstrap_servers=bootstrap_servers(), acks="all", retries=5,
                         linger_ms=20, compression_type="gzip")


def make_consumer(topic: str = TOPIC, group_id: str = GROUP_ID):
    from kafka import KafkaConsumer

    return KafkaConsumer(topic, bootstrap_servers=bootstrap_servers(), group_id=group_id,
                         enable_auto_commit=False, auto_offset_reset="earliest")
