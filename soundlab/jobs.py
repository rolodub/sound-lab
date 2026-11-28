"""Event-driven media jobs (decision 0016): the registry's event log is the bus, rules route
events to jobs, workers run them. The AWS shape at home:

  EventBridge bus   → `events` (append-only, numbered); the dispatcher reads from its cursor
  EventBridge rules → `data/rules.json`: an event pattern → a job kind, a priority, a window
  SQS (+ DLQ)       → `jobs`: priority, lease, attempts with back-off, state "dead" after 3 tries
  Step Functions    → one orchestrator per job kind (here: `proxy` = probe → profile → ffmpeg →
                      verify → register the derived asset → `derived` event)
  Scheduler         → the "offpeak" window (EDF off-peak hours, 22:04–06:04): backfill jobs
                      start only then; interactive jobs (Roland opens a folder) any time

Replaying the log from the start is the backfill: every `ingested` event whose asset needs a
proxy becomes an off-peak job. Re-runnable: one job per (kind, asset) and one proxy per content.
Moving to a real bus later (NATS JetStream in k3s) keeps this table as the outbox.
"""
import json
import logging
import os
import sqlite3
import threading
import time
from pathlib import Path

from . import proxies, registry

log = logging.getLogger("soundlab.jobs")
RULES = Path(__file__).with_name("data") / "rules.json"
OFFPEAK = os.environ.get("SOUNDLAB_OFFPEAK", "22:04-06:04")
# While this file exists no job starts (a running one finishes): a benchmark that measures the
# CPU, e.g. the MoE bench whose experts run on the CPU, pauses the workers (2026-11-28).
PAUSE = os.environ.get("SOUNDLAB_PAUSE_FILE", "/data/PAUSE")
MAX_ATTEMPTS = 3

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
  id INTEGER PRIMARY KEY, kind TEXT NOT NULL, key TEXT NOT NULL UNIQUE, asset_id TEXT,
  priority INTEGER NOT NULL, window TEXT NOT NULL, state TEXT NOT NULL DEFAULT 'queued',
  attempts INTEGER NOT NULL DEFAULT 0, not_before REAL NOT NULL DEFAULT 0, lease_until REAL,
  rule TEXT, event_id INTEGER, created_at REAL NOT NULL, updated_at REAL NOT NULL,
  error TEXT, result TEXT);
CREATE INDEX IF NOT EXISTS jobs_next ON jobs (state, priority, id);
"""
STORAGE = ("tower-nvme", "disk", "AI tower NVMe: derived files (proxies), rebuildable")


def connect(db_path: str) -> sqlite3.Connection:
    db = registry.connect(db_path)
    db.executescript(SCHEMA)
    db.execute("INSERT OR IGNORE INTO storages VALUES (?, ?, ?)", STORAGE)
    db.execute("PRAGMA busy_timeout = 15000")
    db.commit()
    db.row_factory = sqlite3.Row
    return db


def in_window(window: str, now: float | None = None, offpeak: str = OFFPEAK) -> bool:
    if window == "any":
        return True
    t = time.localtime(now if now is not None else time.time())
    m = t.tm_hour * 60 + t.tm_min
    (a, b) = [int(x[:2]) * 60 + int(x[3:]) for x in offpeak.split("-")]
    return (m >= a or m < b) if a > b else (a <= m < b)


def load_rules() -> list[dict]:
    return json.loads(RULES.read_text())


def matches(pattern: dict, ev: sqlite3.Row) -> bool:
    return all((ev[k] if k in ev.keys() else None) == v for k, v in pattern.items())


def asset_row(db, asset_id: str) -> dict | None:
    r = db.execute("SELECT * FROM assets WHERE id = ?", (asset_id,)).fetchone()
    return dict(r) if r else None


def proxy_of(db, asset_id: str) -> sqlite3.Row | None:
    return db.execute("SELECT d.child, i.relpath FROM derivations d JOIN instances i ON i.asset_id = d.child "
                      "AND i.storage = ? WHERE d.parent = ? AND d.operation = 'proxy' AND i.present = 1 "
                      "ORDER BY d.rowid DESC LIMIT 1", (STORAGE[0], asset_id)).fetchone()


def enqueue(db, kind: str, asset_id: str, priority: int, window: str, rule: str, event_id: int | None) -> bool:
    """One job per (kind, asset); a more urgent request raises the priority of a queued job."""
    now = time.time()
    key = f"{kind}:{asset_id}"
    cur = db.execute("INSERT OR IGNORE INTO jobs (kind, key, asset_id, priority, window, rule, event_id, created_at, "
                     "updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                     (kind, key, asset_id, priority, window, rule, event_id, now, now))
    if cur.rowcount:
        return True
    db.execute("UPDATE jobs SET priority = min(priority, ?), window = CASE WHEN ? = 'any' THEN 'any' ELSE window END, "
               "updated_at = ? WHERE key = ? AND state = 'queued'", (priority, window, now, key))
    return False


def wants(kind: str, asset: dict | None, db) -> bool:
    if not asset:
        return False
    if kind == "proxy":
        return proxies.needs_proxy(asset) is not None and proxy_of(db, asset["id"]) is None
    return False


def dispatch(db_path: str, batch: int = 5000) -> int:
    """Route new events to jobs. Returns the number of jobs created."""
    db = connect(db_path)
    rules = load_rules()
    cursor = int((db.execute("SELECT value FROM meta WHERE key = 'cursor:dispatcher'").fetchone() or [0])[0])
    created = 0
    while True:
        evs = db.execute("SELECT * FROM events WHERE id > ? ORDER BY id LIMIT ?", (cursor, batch)).fetchall()
        if not evs:
            break
        for ev in evs:
            for r in rules:
                if not matches(r["match"], ev):
                    continue
                if r["for"] == "asset":
                    ids = [ev["asset_id"]] if ev["asset_id"] else []
                else:                                       # every asset of the folder in the event
                    d = json.loads(ev["details"] or "{}")
                    share, _, folder = (d.get("target") or "").partition("/")
                    ids = [x for (x,) in db.execute("SELECT DISTINCT asset_id FROM instances WHERE share = ? AND "
                                                    "folder = ? AND present = 1 AND asset_id IS NOT NULL", (share, folder))]
                for aid in ids:
                    if wants(r["job"], asset_row(db, aid), db):
                        created += enqueue(db, r["job"], aid, r["priority"], r["window"], r["name"], ev["id"])
            cursor = ev["id"]
        db.execute("INSERT OR REPLACE INTO meta VALUES ('cursor:dispatcher', ?)", (str(cursor),))
        db.commit()
    db.close()
    return created


def claim(db) -> sqlite3.Row | None:
    """Take the most urgent runnable job (its window open), with a 30-minute lease."""
    if os.path.exists(PAUSE):
        return None
    now = time.time()
    windows = ["any"] + (["offpeak"] if in_window("offpeak", now) else [])
    q = (f"UPDATE jobs SET state = 'running', attempts = attempts + 1, lease_until = ?, updated_at = ? WHERE id = ("
         f"SELECT id FROM jobs WHERE (state = 'queued' OR (state = 'running' AND lease_until < ?)) AND not_before <= ? "
         f"AND window IN ({','.join('?' * len(windows))}) ORDER BY priority, id LIMIT 1) RETURNING *")
    r = db.execute(q, (now + 1800, now, now, now, *windows)).fetchone()
    db.commit()
    return r


def run_proxy(db, db_path: str, job, library: str, out_root: str) -> dict:
    asset = asset_row(db, job["asset_id"])
    if proxy_of(db, asset["id"]):
        return {"skipped": "already has a proxy"}
    inst = db.execute("SELECT share, relpath FROM instances WHERE asset_id = ? AND storage = 'truenas' AND present = 1 "
                      "LIMIT 1", (asset["id"],)).fetchone()
    if not inst:
        raise RuntimeError("no readable copy of the original")
    src = os.path.join(library, inst["share"], inst["relpath"])
    res = proxies.make(asset, src, out_root)
    at = time.time()
    rel = os.path.relpath(res["path"], out_root)
    registry._add_asset(db, (res["blake2b"], res["size"], "audio", ".m4a", "mp4", "aac", min(asset.get("sample_rate") or 48000, 48000),
                             None, res["channels"], None, res["duration_s"], 1, None, None, None, None, None, at))
    iid = registry._add_instance(db, res["blake2b"], STORAGE[0], "proxies", rel, res["size"], None, None, at)
    eid = registry.event(db, "derived", at, res["blake2b"], iid, actor=f"job:soundlab proxy {res['profile']}",
                         parent=asset["id"], operation="proxy", profile=res["profile"], ffmpeg=res["ffmpeg"],
                         reason=proxies.needs_proxy(asset), seconds=res["seconds"])
    db.execute("INSERT INTO derivations (child, parent, operation, start_s, end_s, params, event_id) VALUES (?, ?, 'proxy', "
               "0, ?, ?, ?)", (res["blake2b"], asset["id"], asset.get("duration_s"),
                                json.dumps({"profile": res["profile"], "ffmpeg": res["ffmpeg"]}), eid))
    return res


def finish(db, job, result: dict | None = None, error: str | None = None):
    now = time.time()
    if error is None:
        db.execute("UPDATE jobs SET state = 'done', result = ?, error = NULL, updated_at = ? WHERE id = ?",
                   (json.dumps(result), now, job["id"]))
    else:
        dead = job["attempts"] >= MAX_ATTEMPTS
        db.execute("UPDATE jobs SET state = ?, error = ?, not_before = ?, updated_at = ? WHERE id = ?",
                   ("dead" if dead else "queued", error[:500], now + 60 * 4 ** job["attempts"], now, job["id"]))
        registry.event(db, "job_dead" if dead else "job_failed", now, job["asset_id"], None,
                       kind=job["kind"], attempts=job["attempts"], error=error[:300])
    db.commit()


def work_once(db_path: str, library: str, out_root: str) -> str | None:
    db = connect(db_path)
    try:
        job = claim(db)
        if not job:
            return None
        try:
            res = run_proxy(db, db_path, job, library, out_root) if job["kind"] == "proxy" else {"skipped": "unknown kind"}
            finish(db, job, res)
            return "done"
        except Exception as e:  # noqa: BLE001 - a failed job is recorded, the worker goes on
            db.rollback()
            finish(db, job, error=f"{type(e).__name__}: {e}")
            return "failed"
    finally:
        db.close()


def stats(db_path: str) -> dict:
    db = connect(db_path)
    out = {f"{k}:{s}": n for k, s, n in db.execute("SELECT kind, state, count(*) FROM jobs GROUP BY kind, state")}
    db.close()
    return out


def serve(db_path: str, library: str, out_root: str, threads: int = 2, idle: float = 3.0):
    """Dispatcher + workers, forever (the sound-lab-worker service)."""
    stop = threading.Event()

    def worker():
        while not stop.is_set():
            try:
                if work_once(db_path, library, out_root) is None:
                    stop.wait(idle)
            except sqlite3.OperationalError as e:      # database busy: try again shortly
                log.warning("worker: %s", e)
                stop.wait(idle)

    for _ in range(threads):
        threading.Thread(target=worker, daemon=True).start()
    last = 0.0
    while True:
        try:
            n = dispatch(db_path)
            if n:
                log.info("dispatcher: %d new jobs", n)
            if time.time() - last > 600:
                log.info("jobs: %s (off-peak window open: %s)", stats(db_path), in_window("offpeak"))
                last = time.time()
        except sqlite3.OperationalError as e:
            log.warning("dispatcher: %s", e)
        time.sleep(idle)
