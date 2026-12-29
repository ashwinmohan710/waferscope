"""Inspect every held-out wafer and store the results: python -m waferscope.seed"""

import datetime as dt
import json
import sys

from . import db
from .data import CLASSES, ROOT, fetch, load, replay_order
from .inspect import REVIEW_BELOW, Inspector, measure, verdict

BATCH = 25
SECONDS_APART = 6  # the replay spreads the wafers over the hours before now


def already_seeded() -> bool:
    with db.connect() as connection:
        connection.execute(db.SCHEMA)
        return connection.execute("SELECT count(*) AS n FROM inspections").fetchone()["n"] > 0


def main() -> None:
    fetch()
    if "--if-empty" in sys.argv and already_seeded():
        print("database already has results, keeping reviews")
        return
    maps, labels = load("test")
    order = replay_order(len(maps))
    inspector = Inspector()
    start = dt.datetime.now(dt.timezone.utc) - dt.timedelta(seconds=SECONDS_APART * len(maps))
    rows = []
    for n, i in enumerate(order):
        probs = inspector.classify(maps[i])
        predicted, confidence, review = verdict(probs)
        size = measure(maps[i])
        when = start + dt.timedelta(seconds=SECONDS_APART * n)
        row = (n, n // BATCH + 1, when, predicted, confidence, review, CLASSES[labels[i]])
        rows.append(row + tuple(size[k] for k in ("dies", "failed", "yield", "clusters", "largest_cluster")))
    with db.connect() as connection:
        connection.execute("DROP TABLE IF EXISTS inspections")
        connection.execute(db.SCHEMA)
        with connection.cursor() as cursor:
            with cursor.copy(f"COPY inspections ({db.COLUMNS}) FROM STDIN") as copy:
                for row in rows:
                    copy.write_row(row)
        connection.execute("GRANT SELECT ON inspections TO PUBLIC")
    automatic = [r for r in rows if not r[5]]
    routing = {
        "review_below": REVIEW_BELOW,
        "wafers": len(rows),
        "sent_to_review": len(rows) - len(automatic),
        "automatic_accuracy": round(sum(r[3] == r[6] for r in automatic) / max(len(automatic), 1), 4),
    }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "routing.json").write_text(json.dumps(routing, indent=1) + "\n")
    print(json.dumps(routing))


if __name__ == "__main__":
    main()
