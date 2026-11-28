"""Sound asset registry (decision 0016): every sound and video, where it lives, what happened to it.

- An **asset** is a content: its id is the BLAKE2b-256 fingerprint of the whole file. Renaming,
  moving or copying a file does not change the asset.
- An **instance** is a place where that content lives (storage, share, path). Two copies of the
  same content = one asset, two instances. Instances are current state (present or not).
- **Events** are the history: append-only (SQLite triggers refuse UPDATE and DELETE).
- **Labels** (UCS category, kind of sound, rights…) target an asset or a folder, carry their source
  and confidence, and are append-only too: a correction is a new row, the latest row wins.
- **Derivations** are the lineage: a child asset made from parents (region, transcode, mix, patch).

Nothing here ever writes to a storage: the library is only read.
"""
import json
import logging
import os
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor

from . import __version__
from .checksum import digest
from .inventory import COLUMNS, _fit, examine, walk

log = logging.getLogger("soundlab.registry")
ACTOR = f"job:soundlab-{__version__}"

# Technical metadata kept as columns; the rest of the embedded metadata (BWF bext, iXML) goes to
# `assets.embedded` (JSON), read from the file, never written into an original.
TECHNICAL = ("container", "codec", "sample_rate", "bits", "channels", "frames", "duration_s", "audio_streams",
             "video_codec", "width", "height", "frame_rate")
EMBEDDED = tuple(c for c in COLUMNS if c not in TECHNICAL)

# Kind of sound (decision 0016, Roland 2026-11-27): how the sound was obtained, not what it is
# (that is the UCS category).
KINDS_OF_SOUND = ("foley", "field_recording", "production_sound", "studio_recording", "commercial_library",
                  "synthesised", "mix_stem")
LABEL_STATUS = ("proposed", "accepted", "rejected")

SCHEMA = """
PRAGMA journal_mode = WAL;
CREATE TABLE IF NOT EXISTS storages (
  id TEXT PRIMARY KEY, kind TEXT NOT NULL, description TEXT);
CREATE TABLE IF NOT EXISTS assets (
  id TEXT PRIMARY KEY,                       -- BLAKE2b-256 of the whole content
  size INTEGER NOT NULL, media TEXT NOT NULL, ext TEXT,
  container TEXT, codec TEXT, sample_rate INTEGER, bits INTEGER, channels INTEGER, frames INTEGER,
  duration_s REAL, audio_streams INTEGER, video_codec TEXT, width INTEGER, height INTEGER, frame_rate TEXT,
  embedded TEXT,                             -- JSON: bext, iXML… as found in the file
  first_seen REAL NOT NULL);
CREATE TABLE IF NOT EXISTS instances (
  id INTEGER PRIMARY KEY,
  asset_id TEXT REFERENCES assets(id),       -- NULL: the file could not be read whole
  storage TEXT NOT NULL REFERENCES storages(id), share TEXT NOT NULL, relpath TEXT NOT NULL,
  folder TEXT NOT NULL, size INTEGER, mtime REAL, error TEXT,
  present INTEGER NOT NULL DEFAULT 1, first_seen REAL NOT NULL, last_seen REAL NOT NULL,
  UNIQUE (storage, share, relpath));
CREATE INDEX IF NOT EXISTS instances_asset ON instances (asset_id);
CREATE INDEX IF NOT EXISTS instances_folder ON instances (share, folder);
CREATE TABLE IF NOT EXISTS events (
  id INTEGER PRIMARY KEY,
  at REAL NOT NULL,                          -- when it happened
  recorded_at REAL NOT NULL,                 -- when the registry learned it
  type TEXT NOT NULL, actor TEXT NOT NULL,   -- roland | job:<software>-<version> | model:<name>@<version>
  asset_id TEXT, instance_id INTEGER, details TEXT);
CREATE INDEX IF NOT EXISTS events_asset ON events (asset_id);
CREATE INDEX IF NOT EXISTS events_instance ON events (instance_id);
CREATE TRIGGER IF NOT EXISTS events_no_update BEFORE UPDATE ON events
  BEGIN SELECT RAISE(ABORT, 'events are append-only'); END;
CREATE TRIGGER IF NOT EXISTS events_no_delete BEFORE DELETE ON events
  BEGIN SELECT RAISE(ABORT, 'events are append-only'); END;
CREATE TABLE IF NOT EXISTS derivations (
  child TEXT NOT NULL REFERENCES assets(id), parent TEXT NOT NULL REFERENCES assets(id),
  operation TEXT NOT NULL, start_s REAL, end_s REAL, params TEXT, event_id INTEGER REFERENCES events(id));
CREATE TABLE IF NOT EXISTS labels (
  id INTEGER PRIMARY KEY,
  target_kind TEXT NOT NULL CHECK (target_kind IN ('asset', 'folder')),
  target TEXT NOT NULL,                      -- an asset id, or "<share>/<folder>" (storage-independent)
  field TEXT NOT NULL,                       -- ucs_catid, fx_name, kind_of_sound, description, rights_origin…
  value TEXT, source TEXT NOT NULL, confidence REAL,
  status TEXT NOT NULL CHECK (status IN ('proposed', 'accepted', 'rejected')),
  at REAL NOT NULL, event_id INTEGER REFERENCES events(id));
CREATE INDEX IF NOT EXISTS labels_target ON labels (target_kind, target, field);
CREATE TRIGGER IF NOT EXISTS labels_no_update BEFORE UPDATE ON labels
  BEGIN SELECT RAISE(ABORT, 'labels are append-only: add a row'); END;
CREATE TRIGGER IF NOT EXISTS labels_no_delete BEFORE DELETE ON labels
  BEGIN SELECT RAISE(ABORT, 'labels are append-only: add a row'); END;
CREATE VIEW IF NOT EXISTS current_labels AS
  SELECT l.* FROM labels l WHERE l.id = (SELECT max(id) FROM labels x
    WHERE x.target_kind = l.target_kind AND x.target = l.target AND x.field = l.field);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
"""
STORAGES = [("qnap", "nas", "QNAP TS-439 (old NAS, SMB/NFS, read-only account)"),
            ("truenas", "nas", "TrueNAS DXP4800 Plus (decision 0012), NFS read-only")]


def connect(path: str) -> sqlite3.Connection:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    db = sqlite3.connect(path)
    db.executescript(SCHEMA)
    db.executemany("INSERT OR IGNORE INTO storages VALUES (?, ?, ?)", STORAGES)
    db.commit()
    return db


def event(db, type_: str, at: float, asset_id=None, instance_id=None, actor: str = ACTOR, **details) -> int:
    return db.execute("INSERT INTO events (at, recorded_at, type, actor, asset_id, instance_id, details) "
                      "VALUES (?, ?, ?, ?, ?, ?, ?)",
                      (at, time.time(), type_, actor, asset_id, instance_id,
                       json.dumps(details, ensure_ascii=False) if details else None)).lastrowid


def _asset_row(asset_id: str, size: int, media: str, ext: str, info: dict, at: float) -> tuple:
    embedded = {k: info[k] for k in EMBEDDED if info.get(k) not in (None, "", 0)}
    return (asset_id, size, media, ext, *[_fit(info.get(c)) for c in TECHNICAL],
            json.dumps(embedded, ensure_ascii=False) if embedded else None, at)


def _add_asset(db, row: tuple) -> bool:
    return db.execute(f"INSERT OR IGNORE INTO assets VALUES ({', '.join('?' * len(row))})", row).rowcount == 1


def _add_instance(db, asset_id, storage, share, relpath, size, mtime, error, at) -> int:
    return db.execute("INSERT INTO instances (asset_id, storage, share, relpath, folder, size, mtime, error, present, "
                      "first_seen, last_seen) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)",
                      (asset_id, storage, share, relpath, os.path.dirname(relpath), size, mtime, error, at, at)).lastrowid


def import_existing(db_path: str, catalog: str, verify_db: str | None = None, storage: str = "qnap",
                    copy_storage: str = "truenas") -> dict:
    """Seed the registry from what exists: the inventory and fingerprints (`ingested` on the old
    NAS) and the migration proof (`copied`, with `renamed` when the name changed). Done once."""
    db = connect(db_path)
    if db.execute("SELECT 1 FROM meta WHERE key = 'imported:catalog'").fetchone():
        db.close()
        return {"skipped": "already imported"}
    cat = sqlite3.connect(f"file:{catalog}?mode=ro", uri=True)
    cols = ", ".join(f"f.{c}" for c in COLUMNS)
    rows = cat.execute(f"SELECT f.root, f.relpath, f.ext, f.kind, f.size, f.mtime, f.error, f.scanned_at, {cols}, "
                       "c.blake2b, c.error, c.hashed_at FROM files f LEFT JOIN checksums c "
                       "ON c.root = f.root AND c.relpath = f.relpath ORDER BY f.root, f.relpath").fetchall()
    cat.close()
    proof = {}
    if verify_db:
        v = sqlite3.connect(f"file:{verify_db}?mode=ro", uri=True)
        proof = {(r, p): (s, sn, hn, d, t) for r, p, s, sn, hn, d, t in v.execute(
            "SELECT root, relpath, status, size_new, blake2b_new, detail, checked_at FROM verify")}
        v.close()
    n = {"assets": 0, "instances": 0, "unhashed": 0, "copies": 0, "renamed": 0}
    for root, relpath, ext, kind, size, mtime, ferr, scanned_at, *rest in rows:
        info = dict(zip(COLUMNS, rest[:len(COLUMNS)]))
        src, herr, hashed_at = rest[len(COLUMNS):]
        p = proof.get((root, relpath))
        # Unreadable on the old NAS but read whole on the new one: the content is known from the copy.
        h = src or (p[2] if p and p[0] == "ref_error" else None)
        if h:
            n["assets"] += _add_asset(db, _asset_row(h, size or 0, kind, ext, info, hashed_at or scanned_at))
        if not src:
            n["unhashed"] += 1
        err = None if src else (herr or ferr or "not hashed")
        iid = _add_instance(db, src, storage, root, relpath, size, mtime, err, scanned_at)
        n["instances"] += 1
        event(db, "ingested", scanned_at, src, iid, actor="job:soundlab inventory+checksum",
              **({"error": err} if err else {}))
        if p and p[0] in ("ok", "renamed", "ref_error") and (p[2] or h):
            new_rel = p[3] if p[0] == "renamed" else relpath
            cid = _add_instance(db, h, copy_storage, root, new_rel, p[1], None, None, p[4])
            proof_text = {"ok": "fingerprint re-read on the copy: identical",
                          "renamed": "found under another name, fingerprint identical",
                          "ref_error": "unreadable on the source; fingerprint taken on the copy"}[p[0]]
            event(db, "copied", p[4], h, cid, actor="job:soundlab verify", from_instance=iid, proof=proof_text)
            n["copies"] += 1
            if p[0] == "renamed":
                event(db, "renamed", p[4], h, cid, actor="job:soundlab verify", old_relpath=relpath, new_relpath=new_rel)
                n["renamed"] += 1
    db.execute("INSERT INTO meta VALUES ('imported:catalog', ?)", (json.dumps({"at": time.time(), **n}),))
    db.commit()
    db.close()
    return n


def rescan(db_path: str, storage: str, roots: list[str], workers: int = 4) -> dict:
    """Walk the shares of one storage and record what changed since the last look: a new path with a
    known content on this storage is a move (`moved`), an unknown content a new asset (`ingested`),
    a path no longer there `missing`. Unchanged files (same size and time) are not read again."""
    db = connect(db_path)
    if not db.execute("SELECT 1 FROM storages WHERE id = ?", (storage,)).fetchone():
        raise ValueError(f"unknown storage {storage!r}")
    n = {"seen": 0, "hashed": 0, "ingested": 0, "moved": 0, "added": 0, "missing": 0, "changed": 0, "errors": 0}
    for root in roots:
        root = os.path.abspath(root)
        share = os.path.basename(root.rstrip("/"))
        known = {r: (i, a, s, m) for i, r, a, s, m in db.execute(
            "SELECT id, relpath, asset_id, size, mtime FROM instances WHERE storage = ? AND share = ? AND present = 1",
            (storage, share))}
        errors: list = []
        seen, todo, now = set(), [], time.time()
        for relpath, size, mtime in walk(root, errors):
            seen.add(relpath)
            k = known.get(relpath)
            if k and k[1] is not None and k[2] == size and (k[3] is None or k[3] == mtime):
                if k[3] is None:      # imported from the migration proof: the time is learned now
                    db.execute("UPDATE instances SET mtime = ?, last_seen = ? WHERE id = ?", (mtime, now, k[0]))
                continue
            todo.append((relpath, size, mtime))
        unreadable = tuple(p + "/" for p, e in errors if e.startswith("list:"))
        gone = {r: known[r] for r in known if r not in seen and not r.startswith(unreadable)}
        db.execute("UPDATE instances SET last_seen = ? WHERE storage = ? AND share = ? AND present = 1",
                   (now, storage, share))
        gone_by_asset: dict = {}
        for r, (iid, aid, _, _) in gone.items():
            gone_by_asset.setdefault(aid, []).append((r, iid))

        def work(t):
            relpath, size, mtime = t
            path = os.path.join(root, relpath)
            try:
                return t, digest(path), None
            except OSError as e:
                return t, None, f"read: {e.strerror or e}"[:300]

        with ThreadPoolExecutor(workers) as pool:
            for (relpath, size, mtime), h, err in pool.map(work, todo):
                n["hashed"] += 1
                at = time.time()
                k = known.get(relpath)
                if err:
                    n["errors"] += 1
                    if not k:
                        _add_instance(db, None, storage, share, relpath, size, mtime, err, at)
                    continue
                if k:                                   # same path, other size or time
                    if h != k[1]:
                        if _add_asset(db, _new_asset(root, relpath, size, mtime, h, at)):
                            event(db, "ingested", at, h, k[0])
                        event(db, "content_changed", at, h, k[0], previous_asset=k[1])
                        n["changed"] += 1
                    db.execute("UPDATE instances SET asset_id = ?, size = ?, mtime = ? WHERE id = ?",
                               (h, size, mtime, k[0]))
                    continue
                moved_from = gone_by_asset.get(h)
                if moved_from:                          # same content, new path: the instance moves
                    old, iid = moved_from.pop(0)
                    del gone[old]
                    db.execute("UPDATE instances SET relpath = ?, folder = ?, size = ?, mtime = ?, last_seen = ? "
                               "WHERE id = ?", (relpath, os.path.dirname(relpath), size, mtime, at, iid))
                    event(db, "moved", at, h, iid, old_relpath=old, new_relpath=relpath)
                    n["moved"] += 1
                    continue
                if _add_asset(db, _new_asset(root, relpath, size, mtime, h, at)):
                    iid = _add_instance(db, h, storage, share, relpath, size, mtime, None, at)
                    event(db, "ingested", at, h, iid)
                    n["ingested"] += 1
                else:                                   # a known content in a new place: one more copy
                    iid = _add_instance(db, h, storage, share, relpath, size, mtime, None, at)
                    event(db, "instance_added", at, h, iid)
                    n["added"] += 1
        for r, (iid, aid, _, _) in gone.items():
            db.execute("UPDATE instances SET present = 0 WHERE id = ?", (iid,))
            event(db, "missing", now, aid, iid, relpath=r)
            n["missing"] += 1
        n["seen"] += len(seen)
        db.commit()
    db.close()
    return n


def _new_asset(root, relpath, size, mtime, h, at) -> tuple:
    res = examine(root, relpath, size, mtime)
    return _asset_row(h, size, res.kind, res.ext, res.info, at)


def label(db_path: str, target_kind: str, target: str, field: str, value, source: str,
          confidence: float | None = None, status: str = "proposed") -> int:
    """Add a label row (never overwrites one) and its event."""
    if status not in LABEL_STATUS:
        raise ValueError(f"status must be one of {LABEL_STATUS}")
    if field == "kind_of_sound" and value is not None and value not in KINDS_OF_SOUND:
        raise ValueError(f"kind of sound must be one of {KINDS_OF_SOUND}")
    db = connect(db_path)
    at = time.time()
    actor = "roland" if source == "roland" else source
    kind = "labeled" if status == "proposed" else f"label_{status}"
    eid = event(db, kind, at, target if target_kind == "asset" else None, None, actor=actor,
                target_kind=target_kind, target=target, field=field, value=value, confidence=confidence)
    lid = db.execute("INSERT INTO labels (target_kind, target, field, value, source, confidence, status, at, event_id) "
                     "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                     (target_kind, target, field, value, source, confidence, status, at, eid)).lastrowid
    db.commit()
    db.close()
    return lid


def status(db_path: str) -> dict:
    db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    q = lambda sql: db.execute(sql).fetchall()   # noqa: E731
    out = {
        "assets": q("SELECT media, count(*), round(sum(size) / 1e12, 3) FROM assets GROUP BY media"),
        "instances": q("SELECT storage, share, sum(present), sum(1 - present), sum(asset_id IS NULL) "
                       "FROM instances GROUP BY storage, share"),
        "events": q("SELECT type, count(*) FROM events GROUP BY type ORDER BY 2 DESC"),
        "folders": q("SELECT count(DISTINCT share || '/' || folder) FROM instances WHERE present = 1")[0][0],
        "labels": q("SELECT field, status, count(*) FROM current_labels GROUP BY field, status"),
    }
    db.close()
    return out


def propose_ucs(db_path: str, storage: str = "truenas", report_csv: str | None = None) -> dict:
    """Machine proposals (decision 0016, step 2): for each folder of `storage`, its role, kind of
    sound and UCS CatID; per-file CatIDs for the files of mixed folders. Written as `proposed`
    labels with their rule and confidence; run again with a new rule version to add new rows."""
    import csv
    from collections import defaultdict
    from . import ucs
    db = connect(db_path)
    key = f"proposed:{ucs.RULE}:{ucs.CUES}:{storage}"
    if db.execute("SELECT 1 FROM meta WHERE key = ?", (key,)).fetchone():
        db.close()
        return {"skipped": "already proposed with these rule versions"}
    m = ucs.Matcher()
    rows = db.execute("SELECT i.share, i.folder, i.relpath, a.id, a.media, a.embedded FROM instances i "
                      "LEFT JOIN assets a ON a.id = i.asset_id WHERE i.storage = ? AND i.present = 1 "
                      "ORDER BY i.share, i.folder", (storage,)).fetchall()
    folders: dict = defaultdict(list)
    for share, folder, relpath, aid, media, emb in rows:
        folders[(share, folder)].append((relpath, aid, media, json.loads(emb) if emb else {}))
    at = time.time()
    n = {"folders": 0, "thematic": 0, "mixed": 0, "unknown": 0, "no_audio": 0, "production_rushes": 0, "ignored": 0,
         "file_labels": 0, "withdrawn": 0}
    report = []

    written = set()
    # Roland's decisions are never superseded by a machine proposal.
    decided = set(db.execute("SELECT target_kind, target, field FROM current_labels WHERE source = 'roland'"))

    def add(target_kind, target, field, value, source, conf):
        written.add((target_kind, target, field))
        if (target_kind, target, field) in decided:
            return
        db.execute("INSERT INTO labels (target_kind, target, field, value, source, confidence, status, at) "
                   "VALUES (?, ?, ?, ?, ?, ?, 'proposed', ?)", (target_kind, target, field, value, source, conf, at))

    for (share, folder), files in folders.items():
        n["folders"] += 1
        target = f"{share}/{folder}"
        cues = ucs.path_cues(share, folder)
        audio = [f for f in files if f[2] == "audio" and f[1]]
        if cues.get("ignored"):                       # Pro Tools fades (Roland): no category, no kind
            add("folder", target, "folder_role", "ignored", ucs.CUES, 1.0)
            n["ignored"] += 1
            report.append([share, folder, len(files), len(audio), "ignored", "", "", "", "", 1.0])
            continue
        if cues["kind"]:
            add("folder", target, "kind_of_sound", cues["kind"][0], ucs.CUES, cues["kind"][1])
        if not audio:
            role, cid, conf = ("sessions" if cues["session_folder"] else "no_audio"), None, 0.0
            n["no_audio"] += 1
            per_file = []
        elif cues["rushes"]:
            role, cid, conf = "production_rushes", None, 0.0
            n["production_rushes"] += 1
            per_file = []
        else:
            per_file = [(f[1], *m.best(ucs.file_parts(f"{share}/{f[0]}", f[3].get("bext_description")))[:2])
                        for f in audio]
            role, cid, conf = ucs.folder_proposal([(c, k) for _, c, k in per_file])
            n[role] += 1
        add("folder", target, "folder_role", role, ucs.RULE, conf if cid else None)
        if cid and role == "thematic":
            add("folder", target, "ucs_catid", cid, ucs.RULE, conf)
        elif role == "mixed":
            for aid, c, k in per_file:
                if c:
                    add("asset", aid, "ucs_catid", c, ucs.RULE, k)
                    n["file_labels"] += 1
        e = m.entries.get(cid or "", {})
        report.append([share, folder, len(files), len(audio), role, cues["kind"][0] if cues["kind"] else "",
                       cid or "", e.get("category_fr", ""), e.get("subcategory_fr", ""), conf])
    # Proposals of an older rule version that this one does not repeat are withdrawn (a new row,
    # status 'rejected', value empty): the history keeps them, the current view drops them.
    # Never touches a label from Roland.
    for tk, tg, fd in db.execute("SELECT target_kind, target, field FROM current_labels WHERE status = 'proposed' "
                                 "AND source LIKE 'rule:%' AND source NOT IN (?, ?)", (ucs.RULE, ucs.CUES)).fetchall():
        if (tk, tg, fd) not in written:
            db.execute("INSERT INTO labels (target_kind, target, field, value, source, confidence, status, at) "
                       "VALUES (?, ?, ?, NULL, ?, NULL, 'rejected', ?)", (tk, tg, fd, ucs.RULE, at))
            n["withdrawn"] += 1
    event(db, "labeled", at, actor=ucs.RULE, scope=storage, ucs_version=ucs.UCS_VERSION, **n)
    db.execute("INSERT INTO meta VALUES (?, ?)", (key, json.dumps({"at": at, **n})))
    db.commit()
    db.close()
    if report_csv:
        with open(report_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["share", "folder", "files", "audio", "role", "kind_of_sound", "ucs_catid",
                        "categorie", "sous_categorie", "confidence"])
            w.writerows(report)
    return n
