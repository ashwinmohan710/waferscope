"""Web API and the built inspection screen."""

from functools import lru_cache

import numpy as np
import psycopg
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import db
from .data import CLASSES, ROOT, load, replay_order
from .inspect import Inspector

app = FastAPI(title="WaferScope")


@lru_cache(maxsize=1)
def wafers() -> list[np.ndarray]:
    maps, _ = load("test")
    return [maps[i] for i in replay_order(len(maps))]


@lru_cache(maxsize=1)
def inspector() -> Inspector:
    return Inspector()


@app.exception_handler(psycopg.OperationalError)
def database_down(_, __) -> JSONResponse:
    return JSONResponse({"detail": "The database is not reachable."}, status_code=503)


def thumbnail(n: int) -> dict:
    wafer = wafers()[n]
    return {"rows": wafer.shape[0], "cols": wafer.shape[1], "dies": "".join(map(str, wafer.ravel()))}


@app.get("/api/overview")
def overview() -> dict:
    with db.connect() as connection:
        totals = connection.execute(
            "SELECT count(*) AS wafers, avg(yield) AS yield, "
            "count(*) FILTER (WHERE needs_review AND reviewed_as IS NULL) AS waiting, "
            "count(reviewed_as) AS reviewed, max(batch) AS batches FROM inspections"
        ).fetchone()
    return totals | {"classes": CLASSES}


@app.get("/api/batch/{number}")
def batch(number: int) -> list[dict]:
    with db.connect() as connection:
        rows = connection.execute(
            "SELECT * FROM inspections WHERE batch = %s ORDER BY id", (number,)
        ).fetchall()
    if not rows:
        raise HTTPException(404, "no such batch")
    return [row | thumbnail(row["id"]) for row in rows]


@app.get("/api/queue")
def queue(limit: int = 30) -> list[dict]:
    with db.connect() as connection:
        rows = connection.execute(
            "SELECT * FROM inspections WHERE needs_review AND reviewed_as IS NULL "
            "ORDER BY confidence, id LIMIT %s",
            (max(1, min(limit, 100)),),
        ).fetchall()
    return [row | thumbnail(row["id"]) for row in rows]


@app.get("/api/wafer/{number}")
def wafer(number: int) -> dict:
    with db.connect() as connection:
        row = connection.execute("SELECT * FROM inspections WHERE id = %s", (number,)).fetchone()
    if not row:
        raise HTTPException(404, "no such wafer")
    probs = inspector().classify(wafers()[number])
    heat = inspector().attention(wafers()[number])
    top = np.argsort(probs)[::-1][:3]
    return (
        row
        | thumbnail(number)
        | {
            "heat": [round(float(v), 2) for v in heat.ravel()],
            "scores": [{"name": CLASSES[i], "p": round(float(probs[i]), 4)} for i in top],
        }
    )


class Review(BaseModel):
    label: str


@app.post("/api/wafer/{number}/review")
def review(number: int, body: Review) -> dict:
    if body.label not in CLASSES:
        raise HTTPException(422, "unknown pattern")
    with db.connect() as connection:
        row = connection.execute(
            "UPDATE inspections SET reviewed_as = %s, reviewed_at = now() WHERE id = %s RETURNING *",
            (body.label, number),
        ).fetchone()
    if not row:
        raise HTTPException(404, "no such wafer")
    return row


if (ROOT / "web" / "dist").exists():
    app.mount("/", StaticFiles(directory=ROOT / "web" / "dist", html=True), name="web")
