"""Command-line entry points, used by Docker Compose and the Kubernetes jobs.

    python -m reviewpulse.cli ingest  --app 1108187390        # fetch -> store directly
    python -m reviewpulse.cli produce --app 1108187390        # fetch -> Kafka
    python -m reviewpulse.cli produce --from-file data/sample_reviews.json
    python -m reviewpulse.cli consume                         # Kafka -> store (runs until SIGTERM)
    python -m reviewpulse.cli create-topics --partitions 3
    python -m reviewpulse.cli count

The store comes from $DATABASE_URL (Postgres) or falls back to a local SQLite file.
Kafka comes from $KAFKA_BOOTSTRAP_SERVERS.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

from . import stream
from .ingest import fetch_reviews
from .store import open_store

log = logging.getLogger("reviewpulse.cli")


def _load_reviews(args) -> list[dict]:
    if args.from_file:
        data = json.loads(Path(args.from_file).read_text())
        return data["reviews"] if isinstance(data, dict) else data
    reviews = fetch_reviews(args.app, country=args.country, pages=args.pages)
    return [r.to_dict() for r in reviews]


def _retry(fn, what: str, attempts: int = 60, delay: float = 2.0):
    """Dependencies (Postgres, Kafka) may start after us in Compose/Kubernetes."""
    for i in range(1, attempts + 1):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - any connection error
            if i == attempts:
                raise
            log.info("waiting for %s (%s/%s): %s", what, i, attempts, exc)
            time.sleep(delay)


def cmd_ingest(args) -> None:
    store = _retry(open_store, "database")
    n = store.upsert(_load_reviews(args))
    print(f"upserted {n} reviews; store now has {store.count()} rows")


def cmd_produce(args) -> None:
    reviews = _load_reviews(args)
    producer = _retry(stream.make_producer, "kafka")
    n = stream.publish(producer, reviews, topic=args.topic)
    producer.close()
    print(f"published {n} reviews to topic {args.topic!r}")


def cmd_consume(args) -> None:
    store = _retry(open_store, "database")
    consumer = _retry(lambda: stream.make_consumer(args.topic, args.group), "kafka")
    dlq = _retry(stream.make_producer, "kafka")
    totals = stream.run_consumer(consumer, store, dlq, max_batches=args.max_batches,
                                 idle_batches_to_stop=args.stop_when_idle)
    consumer.close()
    dlq.close()
    print(f"consumer stopped: {totals}")


def cmd_create_topics(args) -> None:
    from kafka.admin import KafkaAdminClient, NewTopic
    from kafka.errors import TopicAlreadyExistsError

    admin = _retry(lambda: KafkaAdminClient(bootstrap_servers=stream.bootstrap_servers()),
                   "kafka")
    for name in (args.topic, stream.DLQ_TOPIC):
        try:
            admin.create_topics([NewTopic(name, num_partitions=args.partitions,
                                          replication_factor=args.replication)])
            print(f"created topic {name!r} ({args.partitions} partitions)")
        except TopicAlreadyExistsError:
            print(f"topic {name!r} already exists")
    admin.close()


def cmd_count(args) -> None:
    store = _retry(open_store, "database")
    print(store.count(args.app))


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    p = argparse.ArgumentParser(prog="reviewpulse")
    sub = p.add_subparsers(dest="cmd", required=True)

    def source(sp):
        sp.add_argument("--app", default="1108187390", help="App Store id (default: Apple Music)")
        sp.add_argument("--country", default="us")
        sp.add_argument("--pages", type=int, default=10)
        sp.add_argument("--from-file", help="read reviews from a JSON file instead of the feed")

    sp = sub.add_parser("ingest", help="fetch reviews and write them straight to the store")
    source(sp)
    sp.set_defaults(func=cmd_ingest)

    sp = sub.add_parser("produce", help="fetch reviews and publish them to Kafka")
    source(sp)
    sp.add_argument("--topic", default=stream.TOPIC)
    sp.set_defaults(func=cmd_produce)

    sp = sub.add_parser("consume", help="read reviews from Kafka and write them to the store")
    sp.add_argument("--topic", default=stream.TOPIC)
    sp.add_argument("--group", default=stream.GROUP_ID)
    sp.add_argument("--max-batches", type=int)
    sp.add_argument("--stop-when-idle", type=int, metavar="N",
                    help="exit after N empty polls in a row (for one-off runs and CI)")
    sp.set_defaults(func=cmd_consume)

    sp = sub.add_parser("create-topics", help="create the reviews topic and its dead-letter topic")
    sp.add_argument("--topic", default=stream.TOPIC)
    sp.add_argument("--partitions", type=int, default=3)
    sp.add_argument("--replication", type=int, default=1)
    sp.set_defaults(func=cmd_create_topics)

    sp = sub.add_parser("count", help="print how many reviews are stored")
    sp.add_argument("--app")
    sp.set_defaults(func=cmd_count)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())
