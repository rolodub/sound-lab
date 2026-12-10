"""Review screen (decision 0016, step 3): Roland accepts or corrects the machine's proposals,
folder by folder, in French or English. Standard library only.

- GET  /                       big sets of the library (sets_page.html): overview, branches, listening
- GET  /dossiers               folder review (review_page.html), bilingual FR/EN
- GET  /api/sets               per big set: folders, audio files, hours, share confirmed by Roland
- GET  /api/sets/tree?set=&prefix=    the next level of folders of a set below a prefix
- GET  /api/sets/sample?set=&prefix=&n=  a few random sounds of a set, from different folders
- GET  /api/folders            folders with their proposals and Roland's decisions (filters, sort)
- GET  /api/folder?target=     one folder: its files, durations, per-file proposals
- GET  /api/ucs?q=             UCS search in English and French (names and synonyms)
- GET  /api/audio/<asset id>   listen to a file (byte ranges), read from the library, read-only
- POST /api/label              Roland's decision: {target_kind, target, field, value, status};
                               field big_set on a folder covers its whole branch (sets.py)

Access: HTTP basic auth (user "roland", password from REVIEW_PASSWORD); the host firewall lets
in the home network and the VPN only. Roland's decisions go through `registry.label` (source
"roland"): append-only, and never superseded by a machine proposal.

    python -m soundlab review --db /data/soundlab.sqlite --library /library --port 8795
"""
import base64
import hmac
import json
import mimetypes
import os
import random
import re
import sqlite3
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from . import jobs, proxies, registry, sets, ucs

PAGE = Path(__file__).with_name("review_page.html")
SETS_PAGE = Path(__file__).with_name("sets_page.html")      # big sets, the app's front page
BENCH_PAGE = Path(__file__).with_name("bench_page.html")   # phase 3: listening to the embedding benchmark
FIELDS = {"ucs_catid", "kind_of_sound", "folder_role", "big_set"}
ROLES = ("thematic", "mixed", "production_rushes", "sessions", "no_audio", "unknown", "ignored")
AUDIO_TYPES = {".m4a": "audio/mp4", ".wav": "audio/wav", ".bwf": "audio/wav", ".aif": "audio/aiff", ".aiff": "audio/aiff",
               ".aifc": "audio/aiff", ".mp3": "audio/mpeg", ".flac": "audio/flac", ".ogg": "audio/ogg",
               ".m4a": "audio/mp4"}


class Review:
    def __init__(self, db_path: str, library: str, storage: str = "truenas", proxies_root: str = "/proxies"):
        self.db_path, self.library, self.storage = db_path, Path(library), storage
        self.proxies_root = Path(proxies_root)
        self.ucs = ucs.load()
        self.by_id = {e["catid"]: e for e in self.ucs}
        self.folded = [(e, ucs.fold(" ".join(e[k] or "" for k in ("catid", "category", "subcategory", "category_fr",
                                                                     "subcategory_fr", "synonyms", "synonyms_fr"))))
                       for e in self.ucs]
        self._stats = None
        self.bench_dir = Path(db_path).parent / "bench"

    def bench(self) -> dict:
        """The latest embedding benchmark and Roland's votes (which model found the best neighbours)."""
        f = self.bench_dir / "embed-latest.json"
        if not f.is_file():
            return {"available": False}
        report = json.loads(f.read_text())
        votes: dict[str, str] = {}
        vf = self.bench_dir / "votes.jsonl"
        if vf.is_file():
            for line in vf.read_text().splitlines():
                try:
                    v = json.loads(line)
                except ValueError:
                    continue
                if v.get("report") == report.get("created_at"):
                    votes[v["query"]] = v["model"]           # the latest vote per query wins
        return {"available": True, **report, "votes": votes}

    def vote(self, body: dict) -> dict:
        """Roland's choice for one query sound: the model whose neighbours sound most like it
        ("none" when no model is right). Appended, never rewritten."""
        report = self.bench()
        query, model = str(body.get("query", "")), str(body.get("model", ""))
        if not report.get("available") or not re.fullmatch(r"[0-9a-f]{64}", query):
            raise ValueError("no such query")
        if model not in (*report["models"], "none") or query not in {q["asset"] for q in report["queries"]}:
            raise ValueError("no such model or query")
        with open(self.bench_dir / "votes.jsonl", "a") as f:
            f.write(json.dumps({"report": report["created_at"], "query": query, "model": model, "at": time.time()}) + "\n")
        return {"ok": True}

    def db(self) -> sqlite3.Connection:
        c = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True, timeout=10)
        c.row_factory = sqlite3.Row
        return c

    def stats(self) -> dict:
        """Files, audio files and minutes per folder (computed once: the library changes rarely)."""
        if self._stats is None:
            with self.db() as c:
                self._stats = {r["t"]: dict(r) for r in c.execute(
                    "SELECT i.share || '/' || i.folder AS t, count(*) AS files, "
                    "sum(a.media = 'audio') AS audio, round(sum(coalesce(a.duration_s, 0)) / 60, 1) AS minutes "
                    "FROM instances i LEFT JOIN assets a ON a.id = i.asset_id "
                    "WHERE i.storage = ? AND i.present = 1 GROUP BY t", (self.storage,))}
        return self._stats

    def labels(self, c, kind: str, targets: list[str] | None = None) -> dict:
        """Current label rows per (target, field), and Roland's own latest decision."""
        out: dict = {}
        q = "SELECT target, field, value, source, confidence, status FROM current_labels WHERE target_kind = ?"
        for r in c.execute(q, (kind,)):
            if targets is None or r["target"] in targets:
                out.setdefault(r["target"], {})[r["field"]] = dict(r)
        return out

    def assigned(self) -> dict:
        """Every folder with audio and its big set (recomputed: Roland's decisions change it)."""
        with self.db() as c:
            return sets.assign(self.stats(), self.labels(c, "folder"))

    def sets_overview(self) -> dict:
        rows = sets.overview(self.assigned())
        return {"sets": rows, "audio_total": sum(r["audio"] for r in rows),
                "hours_total": round(sum(r["hours"] for r in rows), 1)}

    def sets_tree(self, q: dict) -> dict:
        set_, prefix = q.get("set", ""), q.get("prefix", "").strip("/")
        if set_ not in sets.SETS:
            raise ValueError("unknown set")
        assigned = self.assigned()
        with self.db() as c:
            decided = sets.decisions(self.labels(c, "folder"))
        here = assigned.get(prefix)
        _, by = sets.resolve(prefix, {}, decided) if prefix else (None, None)
        rows = sets.children(assigned, set_, prefix)
        for r in rows:
            r["decision"] = decided.get(r["target"])
        return {"set": set_, "prefix": prefix, "decided_by": by, "decision": decided.get(prefix),
                "own": here if here and here["set"] == set_ else None, "rows": rows}

    def sets_sample(self, q: dict) -> dict:
        """Up to n random sounds of a set below a prefix, one per folder as far as possible (folders
        drawn in proportion to their audio files), playable ones first. A folder whose sound cannot
        be played yet gets the same event as when Roland opens it (its proxies are made first)."""
        set_, prefix = q.get("set", ""), q.get("prefix", "").strip("/")
        n = max(1, min(int(q.get("n", 5)), 12))
        if set_ not in sets.SETS:
            raise ValueError("unknown set")
        pool = sets.folders_in(self.assigned(), set_, prefix)
        rng = random.Random()
        picked: list[str] = []
        while pool and len(picked) < n:
            t = rng.choices([p[0] for p in pool], weights=[p[1] for p in pool])[0]
            picked.append(t)
            pool = [p for p in pool if p[0] != t]
        out, waiting = [], set()
        with self.db() as c:
            for target in picked:
                share, _, folder = target.partition("/")
                rows = [dict(r) for r in c.execute(
                    "SELECT a.id AS asset, a.ext, a.container, a.codec, a.channels, a.media, i.relpath, "
                    "round(a.duration_s, 1) AS seconds, json_extract(a.embedded, '$.bext_description') AS description, "
                    "(SELECT 1 FROM derivations d JOIN instances i2 ON i2.asset_id = d.child AND i2.storage = "
                    "'tower-nvme' AND i2.present = 1 WHERE d.parent = a.id AND d.operation = 'proxy' LIMIT 1) AS proxy "
                    "FROM instances i JOIN assets a ON a.id = i.asset_id WHERE i.storage = ? AND i.present = 1 "
                    "AND i.share = ? AND i.folder = ? AND a.media = 'audio' ORDER BY random() LIMIT 5",
                    (self.storage, share, folder))]
                for r in rows:
                    r["playable"] = proxies.needs_proxy(r) is None or bool(r["proxy"])
                rows.sort(key=lambda r: not r["playable"])
                if not rows:
                    continue
                r = rows[0]
                if not r["playable"]:
                    waiting.add(target)
                out.append({"asset": r["asset"], "name": r["relpath"].rsplit("/", 1)[-1], "folder": target,
                            "seconds": r["seconds"], "description": r["description"], "playable": r["playable"]})
        if waiting:
            w = jobs.connect(self.db_path)
            for target in waiting:
                registry.event(w, "review_folder_opened", time.time(), actor="roland", target=target)
            w.commit()
            w.close()
        return {"set": set_, "prefix": prefix, "sounds": out}

    def ucs_entry(self, catid: str | None) -> dict | None:
        e = self.by_id.get(catid or "")
        return None if not e else {"catid": e["catid"], "en": f"{e['category']} / {e['subcategory']}",
                                   "fr": f"{e['category_fr']} / {e['subcategory_fr']}",
                                   "explanation": e["explanation"]}

    def folders(self, q: dict) -> dict:
        role = q.get("role", "thematic")
        status = q.get("status", "todo")
        share = q.get("share", "")
        text = ucs.fold(q.get("q", ""))
        sort = q.get("sort", "audio")
        stats = self.stats()
        with self.db() as c:
            labels = self.labels(c, "folder")
        rows = []
        for target, lab in labels.items():
            r = lab.get("folder_role", {})
            if role != "all" and r.get("value") != role:
                continue
            if share and not target.startswith(share + "/"):
                continue
            if text and text not in ucs.fold(target):
                continue
            decided = {f: v for f, v in lab.items() if v["source"] == "roland"}
            done = "ucs_catid" in decided or (r.get("value") not in ("thematic",) and "folder_role" in decided)
            if status == "todo" and done or status == "done" and not done:
                continue
            st = stats.get(target, {})
            cat = lab.get("ucs_catid", {})
            rows.append({"target": target, "files": st.get("files", 0), "audio": st.get("audio") or 0,
                         "minutes": st.get("minutes") or 0, "role": r.get("value"),
                         "catid": cat.get("value"), "catid_conf": cat.get("confidence"), "catid_source": cat.get("source"),
                         "catid_status": cat.get("status"), "ucs": self.ucs_entry(cat.get("value")),
                         "kind": lab.get("kind_of_sound", {}).get("value"),
                         "kind_source": lab.get("kind_of_sound", {}).get("source"), "done": done})
        key = {"audio": lambda x: -x["audio"], "confidence": lambda x: (x["catid_conf"] or 0),
               "path": lambda x: x["target"].lower()}.get(sort, lambda x: -x["audio"])
        rows.sort(key=key)
        total = len(rows)
        off, lim = int(q.get("offset", 0)), min(int(q.get("limit", 50)), 200)
        return {"total": total, "audio_total": sum(r["audio"] for r in rows), "rows": rows[off:off + lim]}

    def folder(self, target: str, opened: bool = True) -> dict:
        """One folder's files. Opening it is an event: the files the browser cannot play get their
        proxy first (rule proxy-when-roland-opens-a-folder, priority 0)."""
        share, _, folder = target.partition("/")
        if opened and target in self.stats():
            w = jobs.connect(self.db_path)
            registry.event(w, "review_folder_opened", time.time(), actor="roland", target=target)
            w.commit()
            w.close()
        with self.db() as c:
            files = [dict(r) for r in c.execute(
                "SELECT i.relpath, a.id AS asset, a.media, a.ext, a.container, a.codec, a.channels, "
                "round(a.duration_s, 1) AS seconds, a.sample_rate, "
                "json_extract(a.embedded, '$.bext_description') AS description, "
                "(SELECT i2.relpath FROM derivations d JOIN instances i2 ON i2.asset_id = d.child AND i2.storage = "
                "'tower-nvme' AND i2.present = 1 WHERE d.parent = a.id AND d.operation = 'proxy' LIMIT 1) AS proxy "
                "FROM instances i LEFT JOIN assets a ON a.id = i.asset_id "
                "WHERE i.storage = ? AND i.present = 1 AND i.share = ? AND i.folder = ? ORDER BY i.relpath LIMIT 300",
                (self.storage, share, folder))]
            per_file = self.labels(c, "asset", [f["asset"] for f in files if f["asset"]])
        for f in files:
            f["name"] = f.pop("relpath").rsplit("/", 1)[-1]
            lab = per_file.get(f["asset"], {}).get("ucs_catid")
            f["ucs"] = self.ucs_entry(lab["value"]) if lab and lab.get("value") else None
            reason = proxies.needs_proxy(f) if f.get("asset") else "no content"
            f["listen"] = "direct" if reason is None else ("proxy" if f.pop("proxy") else
                                                           ("preparing" if f.get("media") == "audio" else "none"))
            f.pop("proxy", None)
            f["playable"] = f["listen"] in ("direct", "proxy")
            for k in ("container", "codec", "channels", "media"):
                f.pop(k, None)
        return {"target": target, "files": files, "preparing": sum(f["listen"] == "preparing" for f in files)}

    def search(self, text: str) -> list[dict]:
        words = ucs.fold(text).split()
        if not words:
            return []
        scored = []
        for e, blob in self.folded:
            if all(w in blob for w in words):
                name = ucs.fold(f"{e['catid']} {e['subcategory']} {e['subcategory_fr']} {e['category']} {e['category_fr']}")
                scored.append((-sum(w in name for w in words), e["catid"], e))
        scored.sort(key=lambda x: (x[0], x[1]))
        return [self.ucs_entry(e["catid"]) for _, _, e in scored[:25]]

    def audio_path(self, asset: str) -> Path | None:
        """The file to send for listening: the original when the browser plays it, else its proxy."""
        if not re.fullmatch(r"[0-9a-f]{64}", asset):
            return None
        with self.db() as c:
            a = c.execute("SELECT * FROM assets WHERE id = ?", (asset,)).fetchone()
            if not a:
                return None
            if proxies.needs_proxy(dict(a)) is None:
                r = c.execute("SELECT share, relpath FROM instances WHERE asset_id = ? AND storage = ? AND present = 1 "
                              "LIMIT 1", (asset, self.storage)).fetchone()
                root, rel = self.library, (r and f"{r['share']}/{r['relpath']}")
            else:
                r = c.execute("SELECT i.relpath FROM derivations d JOIN instances i ON i.asset_id = d.child AND "
                              "i.storage = 'tower-nvme' AND i.present = 1 WHERE d.parent = ? AND d.operation = 'proxy' "
                              "LIMIT 1", (asset,)).fetchone()
                root, rel = self.proxies_root, (r and r["relpath"])
        if not rel:
            return None
        p = (root / rel).resolve()
        return p if root.resolve() in p.parents and p.suffix.lower() in AUDIO_TYPES else None

    def decide(self, body: dict) -> dict:
        kind, target, field = body.get("target_kind"), body.get("target"), body.get("field")
        value, status = body.get("value"), body.get("status", "accepted")
        if kind not in ("folder", "asset") or field not in FIELDS or status not in ("accepted", "rejected"):
            raise ValueError("bad request")
        if field == "ucs_catid" and value is not None and value not in self.by_id:
            raise ValueError("unknown CatID")
        if field == "folder_role" and value not in ROLES:
            raise ValueError("unknown role")
        if field == "big_set":
            if kind != "folder" or (value is not None and value not in sets.SETS) or status != "accepted":
                raise ValueError("unknown set")
            # A branch: any folder, or any folder above one (a share, or a parent without files).
            if not any(t == target or t.startswith(target + "/") for t in self.stats()):
                raise ValueError("unknown folder")
        elif kind == "folder" and target not in self.stats():
            raise ValueError("unknown folder")
        lid = registry.label(self.db_path, kind, target, field, value, "roland", 1.0, status)
        return {"ok": True, "label": lid}


def make_handler(rv: Review, password: str):
    class H(BaseHTTPRequestHandler):
        server_version = "soundlab-review"

        def log_message(self, fmt, *args):          # no file names or decisions in the logs
            pass

        def authorized(self) -> bool:
            h = self.headers.get("Authorization", "")
            if h.startswith("Basic "):
                try:
                    user, _, pw = base64.b64decode(h[6:]).decode().partition(":")
                except ValueError:
                    return False
                return user == "roland" and hmac.compare_digest(pw.encode(), password.encode())
            return False

        def send(self, code: int, body: bytes, ctype: str = "application/json", extra: dict | None = None):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def guard(self) -> bool:
            if self.authorized():
                return True
            self.send(401, b"{}", extra={"WWW-Authenticate": 'Basic realm="Sound Lab review"'})
            return False

        def do_GET(self):
            if not self.guard():
                return
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            try:
                if u.path in ("/", "/dossiers"):
                    return self.send(200, (SETS_PAGE if u.path == "/" else PAGE).read_bytes(), "text/html; charset=utf-8",
                                     {"Content-Security-Policy": "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                                      "script-src 'self' 'unsafe-inline'; media-src 'self'"})
                if u.path == "/bench":
                    return self.send(200, BENCH_PAGE.read_bytes(), "text/html; charset=utf-8",
                                     {"Content-Security-Policy": "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                                      "script-src 'self' 'unsafe-inline'; media-src 'self'"})
                if u.path == "/api/bench":
                    return self.send(200, json.dumps(rv.bench(), ensure_ascii=False).encode())
                if u.path == "/api/sets":
                    return self.send(200, json.dumps(rv.sets_overview(), ensure_ascii=False).encode())
                if u.path == "/api/sets/tree":
                    return self.send(200, json.dumps(rv.sets_tree(q), ensure_ascii=False).encode())
                if u.path == "/api/sets/sample":
                    return self.send(200, json.dumps(rv.sets_sample(q), ensure_ascii=False).encode())
                if u.path == "/api/folders":
                    return self.send(200, json.dumps(rv.folders(q), ensure_ascii=False).encode())
                if u.path == "/api/folder":
                    return self.send(200, json.dumps(rv.folder(q.get("target", ""), opened=q.get("poll") != "1"),
                                                     ensure_ascii=False).encode())
                if u.path == "/api/ucs":
                    return self.send(200, json.dumps(rv.search(q.get("q", "")), ensure_ascii=False).encode())
                if u.path.startswith("/api/audio/"):
                    return self.audio(unquote(u.path[len("/api/audio/"):]))
            except (ValueError, sqlite3.Error) as e:
                return self.send(400, json.dumps({"error": str(e)}).encode())
            self.send(404, b"{}")

        do_HEAD = do_GET

        def audio(self, asset: str):
            p = rv.audio_path(asset)
            if not p or not p.is_file():
                return self.send(404, b"{}")
            size = p.stat().st_size
            start, end = 0, size - 1
            m = re.match(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
            if m and (m.group(1) or m.group(2)):
                if m.group(1):
                    start = int(m.group(1))
                    end = min(int(m.group(2)), size - 1) if m.group(2) else min(start + (8 << 20), size - 1)
                else:
                    start = max(0, size - int(m.group(2)))
            length = end - start + 1
            self.send_response(206 if m else 200)
            self.send_header("Content-Type", AUDIO_TYPES.get(p.suffix.lower(), mimetypes.guess_type(p.name)[0] or "audio/wav"))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(length))
            if m:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            if self.command == "HEAD":
                return
            with open(p, "rb") as f:
                f.seek(start)
                left = length
                while left > 0:
                    chunk = f.read(min(1 << 20, left))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)

        def do_POST(self):
            if not self.guard():
                return
            path = urlparse(self.path).path
            if path not in ("/api/label", "/api/bench/vote"):
                return self.send(404, b"{}")
            try:
                n = int(self.headers.get("Content-Length", 0))
                if n > 10000:
                    raise ValueError("too large")
                body = json.loads(self.rfile.read(n) or b"{}")
                out = rv.decide(body) if path == "/api/label" else rv.vote(body)
                return self.send(200, json.dumps(out).encode())
            except (ValueError, json.JSONDecodeError, sqlite3.Error) as e:
                return self.send(400, json.dumps({"error": str(e)}).encode())

    return H


def serve(db: str, library: str, port: int, host: str = "0.0.0.0", proxies_root: str = "/proxies"):
    password = os.environ.get("REVIEW_PASSWORD", "")
    if len(password) < 8:
        raise SystemExit("REVIEW_PASSWORD missing or too short")
    rv = Review(db, library, proxies_root=proxies_root)
    rv.stats()
    httpd = ThreadingHTTPServer((host, port), make_handler(rv, password))
    print(f"review on {host}:{port} ({time.strftime('%H:%M')})", flush=True)
    httpd.serve_forever()
