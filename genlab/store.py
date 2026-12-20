"""Single-worker job store. Large sample traces stay out of the status feed."""
from contextlib import closing
import json
import sqlite3
from threading import RLock
import time
import uuid

from .data import HOME, WEIGHTS

lock = RLock()
ACTIVE = ("queued", "running", "paused", "sampling")


def connect():
    return sqlite3.connect(HOME / "runs.sqlite3", timeout=15)


def initialize():
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    with closing(connect()) as db, db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("CREATE TABLE IF NOT EXISTS runs (id TEXT PRIMARY KEY, created REAL, doc TEXT, result TEXT)")
    for item in listing(None):
        if item["status"] in ACTIVE:
            update(item["id"], status="interrupted", message="服务重启，任务已中断。可按原参数重跑。")


def create(config):
    rid, now = uuid.uuid4().hex[:12], time.time()
    item = dict(id=rid, created=now, status="queued", config=config, progress=0, history=[],
                log=[], message="已加入本地训练队列", elapsed=0)
    with lock, closing(connect()) as db, db:
        db.execute("INSERT INTO runs VALUES(?,?,?,NULL)", (rid, now, json.dumps(item)))
    return item


def listing(limit=100):
    with closing(connect()) as db:
        rows = db.execute("SELECT doc FROM runs ORDER BY created DESC LIMIT ?", (limit or -1,))
        return [json.loads(row[0]) for row in rows]


def get(rid, result=False):
    with closing(connect()) as db:
        cols = "doc, result" if result else "doc"
        row = db.execute("SELECT " + cols + " FROM runs WHERE id=?", (rid,)).fetchone()
        if not row:
            raise KeyError(rid)
        item = json.loads(row[0])
        if result and row[1]:
            item["result"] = json.loads(row[1])
        return item


def update(rid, *, point=None, result=None, **fields):
    with lock, closing(connect()) as db, db:
        item = get(rid)
        item.update(fields)
        if point is not None:
            item["history"].append(point)
        if "message" in fields:
            item["log"].append([time.time(), fields["message"]])
        if result is not None:
            db.execute("UPDATE runs SET result=? WHERE id=?", (json.dumps(result, allow_nan=False), rid))
        db.execute("UPDATE runs SET doc=? WHERE id=?", (json.dumps(item, allow_nan=False), rid))
        return item
