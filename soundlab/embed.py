"""Audio embedding benchmark (roadmap phase 3): which model understands this library best?

A sample of the library (a balanced corpus of a few thousand sounds over the UCS categories, and
~200 query sounds) is embedded by each candidate model; the vectors go to LanceDB (one table per
model, rebuildable); for each query sound the 10 nearest sounds are measured against the UCS
categories proposed so far (rule-based, noisy: a relative measure between models, not a score of
truth) and saved for Roland to listen to on the review screen (/bench).

- Read-only on the library and the registry: the sample is read from `soundlab.sqlite` with SELECT
  only; audio is decoded by ffmpeg from the original, or from its proxy when the browser could not
  play it (Pyramix, SD2, multichannel, AIFF).
- Models pinned by commit and weight hash (checked when the image is built), run offline
  (`--network none`, HF_HUB_OFFLINE=1), on the GPU under a lease (decision 0013).
- The first 10 s of each sound after its leading silence: what a CLAP model hears (it is trained
  on 10 s windows); long sounds are thereby judged on their start.
"""
import json
import logging
import os
import random
import sqlite3
import subprocess
import time
from collections import defaultdict
from pathlib import Path

from . import proxies, ucs

log = logging.getLogger("soundlab.embed")

# Candidate models: pinned in data/embed_models.json (commit, licence, weights sha256), fetched and
# checked when the GPU image is built (fetch_models.py).
MODELS = json.loads((Path(__file__).with_name("data") / "embed_models.json").read_text())["models"]
SECONDS = 10.0
SKIP_ROLES = ("ignored", "production_rushes", "sessions", "no_audio")

SAMPLE_SQL = """
WITH inst AS (SELECT asset_id, min(id) AS iid FROM instances
               WHERE storage = ? AND present = 1 AND asset_id IS NOT NULL GROUP BY asset_id),
     lab AS (SELECT target_kind, target, field, value FROM current_labels
              WHERE status != 'rejected' AND field IN ('folder_role', 'ucs_catid'))
SELECT a.id, a.duration_s, i.share, i.folder, i.relpath,
       COALESCE(al.value, fl.value) AS catid, COALESCE(al.value IS NOT NULL, 0) AS own_label, ro.value AS role
  FROM assets a JOIN inst ON inst.asset_id = a.id JOIN instances i ON i.id = inst.iid
  LEFT JOIN lab ro ON ro.target_kind = 'folder' AND ro.field = 'folder_role' AND ro.target = i.share || '/' || i.folder
  LEFT JOIN lab fl ON fl.target_kind = 'folder' AND fl.field = 'ucs_catid' AND fl.target = i.share || '/' || i.folder
  LEFT JOIN lab al ON al.target_kind = 'asset' AND al.field = 'ucs_catid' AND al.target = a.id
 WHERE a.media = 'audio' AND a.duration_s BETWEEN ? AND ?
"""


def candidates(db, storage: str = "truenas", min_s: float = 0.5, max_s: float = 120.0) -> list[dict]:
    """Sounds with a proposed (or accepted) UCS category, outside rushes, Pro Tools fades and sessions."""
    rows = db.execute(SAMPLE_SQL, (storage, min_s, max_s)).fetchall()
    cols = ("asset", "duration_s", "share", "folder", "relpath", "catid", "own_label", "role")
    out = [dict(zip(cols, r)) for r in rows]
    return [r for r in out if r["catid"] and (r["role"] or "") not in SKIP_ROLES]


def sample(rows: list[dict], corpus: int = 4000, queries: int = 200, per_folder: int = 12,
           min_per_cat: int = 5, seed: int = 7) -> tuple[list[dict], list[dict]]:
    """A corpus balanced over the categories (round robin, at most `per_folder` sounds of one folder:
    a recording session must not fill a category) and queries spread over the categories that have
    at least `min_per_cat` sounds in the corpus (one per category, then a second round)."""
    rnd = random.Random(seed)
    rows = rows[:]
    rnd.shuffle(rows)
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_cat[r["catid"]].append(r)
    folders: dict[str, int] = defaultdict(int)
    chosen: dict[str, list[dict]] = defaultdict(list)
    taken = 0
    pools = {c: iter(v) for c, v in by_cat.items()}
    while taken < corpus and pools:
        for cat in list(pools):
            for r in pools[cat]:
                key = f"{r['share']}/{r['folder']}"
                if folders[key] < per_folder:
                    folders[key] += 1
                    chosen[cat].append(r)
                    taken += 1
                    break
            else:
                del pools[cat]
            if taken >= corpus:
                break
    corpus_rows = [r for v in chosen.values() for r in v]
    eligible = sorted((c for c, v in chosen.items() if len(v) >= min_per_cat), key=lambda c: -len(chosen[c]))
    qs: list[dict] = []
    for round_ in range(3):
        for cat in eligible:
            if len(qs) >= queries:
                break
            if round_ < len(chosen[cat]):
                qs.append(chosen[cat][round_])
    return corpus_rows, qs[:queries]


def source_path(db, asset: dict, library: str, proxies_root: str, storage: str = "truenas") -> str | None:
    """The file to decode: the original when ffmpeg reads it as such, else its proxy (Pyramix, SD2…)."""
    cur = db.execute("SELECT * FROM assets WHERE id = ?", (asset["asset"],))
    a = cur.fetchone()
    row = dict(zip([d[0] for d in cur.description], a)) if a else {}
    if proxies.needs_proxy(row) in (None, "multichannel", "aiff", "format"):
        return os.path.join(library, asset["share"], asset["relpath"])
    r = db.execute("SELECT i.relpath FROM derivations d JOIN instances i ON i.asset_id = d.child AND i.storage = "
                   "'tower-nvme' AND i.present = 1 WHERE d.parent = ? AND d.operation = 'proxy' LIMIT 1",
                   (asset["asset"],)).fetchone()
    return os.path.join(proxies_root, r[0]) if r else None


RATE = 48000      # decoded once at 48 kHz (CLAP); 16 kHz (AST) is derived from it


def decode(path: str, rate: int = RATE, seconds: float = SECONDS):
    """Mono float32 at `rate`: the first `seconds` after the leading silence (empty when unreadable)."""
    import numpy as np
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-af",
           f"silenceremove=start_periods=1:start_threshold=-60dB,atrim=0:{seconds}",
           "-ac", "1", "-ar", str(rate), "-f", "f32le", "-"]
    try:
        out = subprocess.run(cmd, capture_output=True, timeout=120, check=True).stdout
    except (subprocess.SubprocessError, OSError):
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(out, dtype=np.float32).copy()


class Embedder:
    """One candidate model on one device; vectors are L2-normalised."""

    def __init__(self, key: str, device: str = "cuda"):
        import torch
        from transformers import ASTFeatureExtractor, ASTModel, ClapModel, ClapProcessor
        self.key, self.spec, self.device, self.torch = key, MODELS[key], device, torch
        repo, rev = self.spec["repo"], self.spec["revision"]
        if self.spec["kind"] == "clap":
            self.model = ClapModel.from_pretrained(repo, revision=rev).to(device).eval()
            self.proc = ClapProcessor.from_pretrained(repo, revision=rev)
        else:
            self.model = ASTModel.from_pretrained(repo, revision=rev).to(device).eval()
            self.proc = ASTFeatureExtractor.from_pretrained(repo, revision=rev)

    @property
    def has_text(self) -> bool:
        return self.spec["kind"] == "clap"

    def _norm(self, t):
        return self.torch.nn.functional.normalize(t.float(), dim=-1).cpu().numpy()

    def audio(self, waves: list) -> "np.ndarray":
        torch, rate = self.torch, self.spec["rate"]
        with torch.inference_mode():
            if self.spec["kind"] == "clap":
                # The audio tower and its projection called directly: the same in every transformers
                # version (get_audio_features changed its return type in v5).
                f = self.proc.feature_extractor(waves, sampling_rate=rate, return_tensors="pt")
                kw = {"input_features": f["input_features"].to(self.device)}
                if "is_longer" in f:
                    kw["is_longer"] = f["is_longer"].to(self.device)
                pooled = self.model.audio_model(**kw).pooler_output
                return self._norm(self.model.audio_projection(pooled))
            f = self.proc(waves, sampling_rate=rate, return_tensors="pt")
            out = self.model(input_values=f["input_values"].to(self.device))
            return self._norm(out.pooler_output)

    def text(self, texts: list[str]) -> "np.ndarray":
        torch = self.torch
        with torch.inference_mode():
            t = self.proc.tokenizer(texts, padding=True, return_tensors="pt")
            pooled = self.model.text_model(input_ids=t["input_ids"].to(self.device),
                                           attention_mask=t["attention_mask"].to(self.device)).pooler_output
            return self._norm(self.model.text_projection(pooled))


def nearest(vectors, q: int, k: int = 10, exclude=None) -> list[tuple[int, float]]:
    """Indices and cosine similarities of the k nearest rows to row q (itself and `exclude` left out)."""
    import numpy as np
    sims = vectors @ vectors[q]
    sims[q] = -np.inf
    if exclude is not None:
        sims[exclude] = -np.inf
    top = np.argpartition(-sims, k)[:k]
    top = top[np.argsort(-sims[top])]
    return [(int(i), float(sims[i])) for i in top if np.isfinite(sims[i])]


def score(vectors, rows: list[dict], query_idx: list[int], k: int = 10) -> dict:
    """Precision@k of the category among the neighbours: all neighbours, and neighbours from other
    folders only (sounds of one session resemble each other, a weaker test); chance level for
    comparison; share of neighbours from the same folder."""
    import numpy as np
    folder = np.array([f"{r['share']}/{r['folder']}" for r in rows])
    cat = np.array([r["catid"] for r in rows])
    p_all, p_other, same_folder, chance = [], [], [], []
    per_query = {}
    for q in query_idx:
        nn = nearest(vectors, q, k)
        nn_o = nearest(vectors, q, k, exclude=np.where(folder == folder[q])[0])
        p_all.append(np.mean([cat[i] == cat[q] for i, _ in nn]) if nn else 0.0)
        p_other.append(np.mean([cat[i] == cat[q] for i, _ in nn_o]) if nn_o else 0.0)
        same_folder.append(np.mean([folder[i] == folder[q] for i, _ in nn]) if nn else 0.0)
        others = folder != folder[q]
        chance.append(float(np.mean(cat[others] == cat[q])) if others.any() else 0.0)
        per_query[q] = nn_o
    r3 = lambda xs: round(float(np.mean(xs)), 3) if xs else None  # noqa: E731
    return {"p_at_k": r3(p_all), "p_at_k_other_folders": r3(p_other), "same_folder_share": r3(same_folder),
            "chance_other_folders": r3(chance), "k": k, "queries": len(query_idx), "_neighbours": per_query}


def text_score(emb, vectors, rows: list[dict], min_items: int = 10, k: int = 10) -> list[dict]:
    """Text search: each UCS category's English explanation as the query; precision@k of its category."""
    import numpy as np
    entries = {e["catid"]: e for e in ucs.load()}
    cat = np.array([r["catid"] for r in rows])
    cats = [c for c in sorted(set(cat)) if (cat == c).sum() >= min_items and c in entries]
    if not cats:
        return []
    texts = [f"{entries[c]['category'].title()} {entries[c]['subcategory'].title()}: {entries[c]['explanation']}" for c in cats]
    tv = emb.text(texts)
    out = []
    for c, t, v in zip(cats, texts, tv):
        sims = vectors @ v
        top = np.argsort(-sims)[:k]
        out.append({"catid": c, "text": t, "p_at_k": round(float(np.mean(cat[top] == c)), 3),
                    "chance": round(float(np.mean(cat == c)), 3)})
    return out


def store(lance_dir: str, key: str, vectors, rows: list[dict]) -> int:
    """The vectors in LanceDB, one table per model (overwritten: a benchmark is rebuildable)."""
    import lancedb
    import pyarrow as pa
    db = lancedb.connect(lance_dir)
    table = pa.table({
        "asset_id": [r["asset"] for r in rows],
        "catid": [r["catid"] for r in rows],
        "share": [r["share"] for r in rows],
        "folder": [r["folder"] for r in rows],
        "name": [os.path.basename(r["relpath"]) for r in rows],
        "duration_s": [float(r["duration_s"] or 0) for r in rows],
        "vector": pa.FixedSizeListArray.from_arrays(pa.array(vectors.astype("float32").ravel()), vectors.shape[1]),
    })
    t = db.create_table(f"bench_{key.replace('-', '_')}", data=table, mode="overwrite")
    return t.count_rows()


def _cosine(query):
    try:
        return query.distance_type("cosine")
    except AttributeError:                       # older lancedb
        return query.metric("cosine")


def lance_agrees(lance_dir: str, key: str, vectors, rows: list[dict], query_idx: list[int]) -> float:
    """Share of queries whose LanceDB nearest neighbour is the exact (numpy) one: the index is sound."""
    import lancedb
    t = lancedb.connect(lance_dir).open_table(f"bench_{key.replace('-', '_')}")
    ok = 0
    for q in query_idx[:20]:
        hits = _cosine(t.search(vectors[q])).limit(2).to_list()
        ids = [h["asset_id"] for h in hits if h["asset_id"] != rows[q]["asset"]]
        best = nearest(vectors, q, 1)
        ok += bool(ids and best and ids[0] == rows[best[0][0]]["asset"])
    return round(ok / max(1, min(20, len(query_idx))), 3)


def run(db_path: str, library: str, proxies_root: str, lance_dir: str, out_dir: str, models: list[str] | None = None,
        corpus: int = 4000, queries: int = 200, device: str = "cuda", batch: int = 16, storage: str = "truenas") -> str:
    import numpy as np
    t0 = time.time()
    db = sqlite3.connect(db_path, timeout=60)           # SELECT only: the registry is not written here
    rows = candidates(db, storage)
    corpus_rows, query_rows = sample(rows, corpus, queries)
    log.info("sample: %d candidates, corpus %d sounds in %d categories, %d queries", len(rows), len(corpus_rows),
             len({r['catid'] for r in corpus_rows}), len(query_rows))
    paths = [source_path(db, r, library, proxies_root, storage) for r in corpus_rows]
    db.close()
    keep = [i for i, p in enumerate(paths) if p]
    corpus_rows, paths = [corpus_rows[i] for i in keep], [paths[i] for i in keep]
    index = {r["asset"]: i for i, r in enumerate(corpus_rows)}
    query_idx = [index[q["asset"]] for q in query_rows if q["asset"] in index]
    # Decoded once, in parallel, kept in half precision (4,000 sounds × 10 s ≈ 3.8 GB).
    from concurrent.futures import ThreadPoolExecutor
    ts = time.time()
    with ThreadPoolExecutor(8) as ex:
        waves48 = [w.astype(np.float16) for w in ex.map(decode, paths)]
    log.info("decoded %d sounds in %.0f s", len(paths), time.time() - ts)
    silent = {i for i, w in enumerate(waves48) if w.size < RATE // 10}
    report = {"created_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "seconds_per_sound": SECONDS,
              "corpus": len(corpus_rows), "categories": len({r["catid"] for r in corpus_rows}),
              "labels_note": "categories are the rule-based proposals of decision 0016 (few accepted yet): "
                             "a relative measure between models, not the truth",
              "models": {}, "queries": []}
    neighbours: dict[str, dict] = {}
    for key in models or list(MODELS):
        spec = MODELS[key]
        rate = spec["rate"]
        emb = Embedder(key, device)
        ts = time.time()
        vecs = []
        for s in range(0, len(paths), batch):
            chunk = []
            for i in range(s, min(len(paths), s + batch)):
                w = waves48[i].astype(np.float32) if i not in silent else np.zeros(RATE, dtype=np.float32)
                if rate != RATE:
                    from scipy.signal import resample_poly
                    w = resample_poly(w, rate, RATE).astype(np.float32)
                chunk.append(w)
            vecs.append(emb.audio(chunk))
        vectors = np.concatenate(vecs)
        took = time.time() - ts
        res = score(vectors, corpus_rows, query_idx)
        neighbours[key] = res.pop("_neighbours")
        stored = store(lance_dir, key, vectors, corpus_rows)
        report["models"][key] = {
            **{k: spec[k] for k in ("repo", "revision", "licence", "about")}, "dimensions": int(vectors.shape[1]),
            "embed_seconds": round(took, 1), "sounds_per_second": round(len(paths) / max(took, 1e-6), 1),
            "unreadable_or_silent": len(silent), "lancedb_rows": stored,
            "lancedb_agrees": lance_agrees(lance_dir, key, vectors, corpus_rows, query_idx),
            **res, "text": text_score(emb, vectors, corpus_rows) if emb.has_text else []}
        log.info("%s: %s", key, {k: v for k, v in report["models"][key].items() if k != "text"})
        del emb
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass
    brief = lambda i: {"asset": corpus_rows[i]["asset"], "catid": corpus_rows[i]["catid"],  # noqa: E731
                       "name": os.path.basename(corpus_rows[i]["relpath"]),
                       "folder": f"{corpus_rows[i]['share']}/{corpus_rows[i]['folder']}"}
    for q in query_idx:
        report["queries"].append({**brief(q), "neighbours": {
            k: [{**brief(i), "sim": round(s, 3)} for i, s in nn[q]] for k, nn in neighbours.items()}})
    report["total_seconds"] = round(time.time() - t0, 1)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    out = Path(out_dir) / f"embed-{time.strftime('%Y%m%d-%H%M')}.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1))
    latest = Path(out_dir) / "embed-latest.json"
    latest.write_text(out.read_text())
    return str(out)
