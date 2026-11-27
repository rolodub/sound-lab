"""Prove the NAS migration bit for bit (decision 0012): re-hash every catalogued file on the NEW
copy and compare it with the BLAKE2b fingerprint taken on the old NAS (`checksum`).

Read-only on both sides: the catalog is opened read-only, the new copy is mounted read-only; the
results go to their own SQLite file. Resumable: files already found identical are skipped.
Statuses: ok, diff (content differs), size (size differs, not hashed), missing (not on the new
copy), ref_error (the old NAS could not be read at checksum time: hashed, nothing to compare),
error (the new copy could not be read), renamed (identical content found under another name: old Mac
names with ":", accents in a legacy encoding or a trailing space reach the new NAS with other
characters; the name actually found is kept in `detail`, the fingerprint proves it is the same file).
"""
import csv
import logging
import os
import re
import sqlite3
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor

from .checksum import digest

log = logging.getLogger("soundlab.verify")
SCHEMA = """
CREATE TABLE IF NOT EXISTS verify (
  root TEXT NOT NULL, relpath TEXT NOT NULL, status TEXT NOT NULL, size_ref INTEGER, size_new INTEGER,
  blake2b_ref TEXT, blake2b_new TEXT, detail TEXT, checked_at REAL NOT NULL, PRIMARY KEY (root, relpath));
"""


def name_key(name: str) -> str:
    """ASCII letters and digits only: the parts of a name that every encoding keeps."""
    return re.sub(r"[^A-Za-z0-9]", "", unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode())


def resolve(mount: str, relpath: str, limit: int = 8) -> list[str]:
    """Paths on `mount` whose every component has the same key as `relpath`'s (at most `limit`)."""
    found = [""]
    for part in relpath.split("/"):
        key, nxt = name_key(part), []
        for base in found:
            here = os.path.join(mount, base)
            if os.path.lexists(os.path.join(here, part)):
                nxt.append(os.path.join(base, part))
                continue
            try:
                nxt += [os.path.join(base, n) for n in sorted(os.listdir(here)) if key and name_key(n) == key]
            except OSError:
                pass
        found = nxt[:limit]
        if not found:
            return []
    return [f for f in found if f != relpath and os.path.isfile(os.path.join(mount, f))]


def check(mount: str, relpath: str, size: int | None, ref: str | None, ref_err: str | None) -> tuple:
    """(status, size_new, hash_new, detail) for one file."""
    path = os.path.join(mount, relpath)
    try:
        st = os.stat(path)
    except FileNotFoundError:
        if not ref or ref_err is not None:
            return "missing", None, None, None
        for cand in resolve(mount, relpath):
            p2 = os.path.join(mount, cand)
            try:
                if (size is None or os.stat(p2).st_size == size) and digest(p2) == ref:
                    return "renamed", size, ref, cand
            except OSError:
                continue
        return "missing", None, None, None
    except OSError as e:
        return "error", None, None, f"{e.strerror or e}"[:300]
    if ref_err is None and size is not None and st.st_size != size:
        return "size", st.st_size, None, None
    try:
        h = digest(path)
    except OSError as e:
        return "error", st.st_size, None, f"{e.strerror or e}"[:300]
    if ref_err is not None or not ref:
        return "ref_error", st.st_size, h, ref_err
    return ("ok" if h == ref else "diff"), st.st_size, h, None


def run(roots: list[str], catalog: str, db_path: str, workers: int = 4, commit_every: int = 200) -> dict:
    mounts = {os.path.basename(os.path.abspath(r).rstrip("/")): os.path.abspath(r) for r in roots}
    cat = sqlite3.connect(f"file:{catalog}?mode=ro", uri=True)
    rows = cat.execute("SELECT root, relpath, size, blake2b, error FROM checksums WHERE root IN (%s) "
                       "ORDER BY root, relpath" % ",".join("?" * len(mounts)), list(mounts)).fetchall()
    cat.close()
    db = sqlite3.connect(db_path)
    db.executescript(SCHEMA)
    done = {(r, p) for r, p in db.execute("SELECT root, relpath FROM verify WHERE status IN ('ok', 'renamed')")}
    todo = [x for x in rows if (x[0], x[1]) not in done]
    total = sum(x[2] or 0 for x in todo)
    log.info("%d catalogued files, %d to verify (%.2f TB)", len(rows), len(todo), total / 1e12)

    def work(x):
        r, p, s, h, e = x
        return x, check(mounts[r], p, s, h, e)

    counts: dict[str, int] = {}
    nbytes, t0 = 0, time.time()
    with ThreadPoolExecutor(workers) as pool:
        for i, ((r, p, s, h, e), (status, size_new, h_new, detail)) in enumerate(pool.map(work, todo), 1):
            db.execute("INSERT OR REPLACE INTO verify VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                       (r, p, status, s, size_new, h, h_new, detail, time.time()))
            counts[status] = counts.get(status, 0) + 1
            nbytes += s or 0
            if i % commit_every == 0:
                db.commit()
                rate = nbytes / max(1, time.time() - t0)
                log.info("%d / %d files, %.0f / %.0f GB, %.0f MB/s, %.1f h left, %s", i, len(todo), nbytes / 1e9,
                         total / 1e9, rate / 1e6, (total - nbytes) / max(rate, 1) / 3600, counts)
    db.commit()
    summary = dict(db.execute("SELECT status, count(*) FROM verify GROUP BY status").fetchall())
    db.close()
    return {"catalogued": len(rows), "by_status": summary}


def export_problems(db_path: str, out_csv: str) -> int:
    """Every file that is not "ok", for review (CSV)."""
    db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    rows = db.execute("SELECT root, relpath, status, size_ref, size_new, detail FROM verify "
                      "WHERE status NOT IN ('ok', 'renamed') ORDER BY status, root, relpath").fetchall()
    db.close()
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["root", "relpath", "status", "size_ref", "size_new", "detail"])
        w.writerows(rows)
    return len(rows)


def export_renamed(db_path: str, out_csv: str) -> int:
    """Old name -> name found on the new NAS, for the files proven identical under another name."""
    db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    rows = db.execute("SELECT root, relpath, detail FROM verify WHERE status = 'renamed' ORDER BY root, relpath").fetchall()
    db.close()
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["root", "old_relpath", "new_relpath"])
        w.writerows(rows)
    return len(rows)
