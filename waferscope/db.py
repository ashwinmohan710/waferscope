"""Inspection results and reviewer decisions in PostgreSQL."""

import os

import psycopg
from psycopg.rows import dict_row

URL = os.environ.get("DATABASE_URL", "postgresql://waferscope:waferscope@localhost:5432/waferscope")

SCHEMA = """
CREATE TABLE IF NOT EXISTS inspections (
    id              integer PRIMARY KEY,
    batch           integer NOT NULL,
    inspected_at    timestamptz NOT NULL,
    predicted       text NOT NULL,
    confidence      real NOT NULL,
    needs_review    boolean NOT NULL,
    dataset_label   text NOT NULL,
    dies            integer NOT NULL,
    failed          integer NOT NULL,
    yield           real NOT NULL,
    clusters        integer NOT NULL,
    largest_cluster integer NOT NULL,
    reviewed_as     text,
    reviewed_at     timestamptz
);
CREATE INDEX IF NOT EXISTS inspections_time ON inspections (inspected_at);
CREATE INDEX IF NOT EXISTS inspections_queue ON inspections (needs_review, reviewed_as);
"""

COLUMNS = (
    "id, batch, inspected_at, predicted, confidence, needs_review, dataset_label, "
    "dies, failed, yield, clusters, largest_cluster"
)


def connect() -> psycopg.Connection:
    return psycopg.connect(URL, row_factory=dict_row, autocommit=True, connect_timeout=5)
