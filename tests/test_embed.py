"""Embedding benchmark (phase 3): sample balance, metrics, the listening screen and its votes."""
import json
import sqlite3

import numpy as np
import pytest

from soundlab import embed, registry, review

from test_registry import seeded  # noqa: F401
from test_inventory import library  # noqa: F401
from test_review import call, server  # noqa: F401


def rows(n_cats=6, per_cat=30, folders_per_cat=3):
    out = []
    for c in range(n_cats):
        for k in range(per_cat):
            out.append({"asset": f"{c:02d}{k:062d}", "duration_s": 3.0, "share": "SonoCD",
                        "folder": f"cat{c}/f{k % folders_per_cat}", "relpath": f"cat{c}/f{k % folders_per_cat}/s{k}.wav",
                        "catid": f"CAT{c}", "own_label": 0, "role": "thematic"})
    return out


def test_models_are_pinned_with_a_permissive_licence():
    for key, m in embed.MODELS.items():
        assert len(m["revision"]) == 40 and len(m["sha256"]) == 64, key
        assert m["licence"] in ("apache-2.0", "mit", "bsd-3-clause"), key


def test_sample_is_balanced_and_no_folder_fills_a_category():
    corpus, queries = embed.sample(rows(), corpus=60, queries=10, per_folder=4)
    cats = {r["catid"] for r in corpus}
    assert len(corpus) == 60 and len(cats) == 6
    assert max(sum(r["catid"] == c for r in corpus) for c in cats) <= 12       # 3 folders x 4
    by_folder = {}
    for r in corpus:
        by_folder[(r["share"], r["folder"])] = by_folder.get((r["share"], r["folder"]), 0) + 1
    assert max(by_folder.values()) <= 4
    assert len(queries) == 10 and len({q["catid"] for q in queries}) == 6 and all(q in corpus for q in queries)


def test_score_rewards_vectors_that_group_categories():
    corpus, queries = embed.sample(rows(), corpus=120, queries=12, per_folder=10)
    idx = {r["asset"]: i for i, r in enumerate(corpus)}
    q = [idx[x["asset"]] for x in queries]
    rnd = np.random.default_rng(0)
    centres = {f"CAT{c}": rnd.normal(size=16) for c in range(6)}
    good = np.stack([centres[r["catid"]] + 0.1 * rnd.normal(size=16) for r in corpus])
    good /= np.linalg.norm(good, axis=1, keepdims=True)
    bad = rnd.normal(size=(len(corpus), 16))
    bad /= np.linalg.norm(bad, axis=1, keepdims=True)
    s_good, s_bad = embed.score(good, corpus, q), embed.score(bad, corpus, q)
    assert s_good["p_at_k_other_folders"] > 0.9 > s_bad["p_at_k_other_folders"]
    assert 0.05 < s_good["chance_other_folders"] < 0.2          # same category, other folders, by chance
    nn = s_good["_neighbours"][q[0]]
    assert len(nn) == 10 and all(corpus[i]["folder"] != corpus[q[0]]["folder"] for i, _ in nn)


def test_candidates_skip_rushes_and_unlabelled(seeded):  # noqa: F811
    reg, _, _ = seeded
    registry.propose_ucs(reg)
    db = sqlite3.connect(reg)
    found = embed.candidates(db)
    assert all(r["catid"] and r["role"] not in embed.SKIP_ROLES for r in found)


@pytest.fixture
def bench_report(server):  # noqa: F811
    base, rv, reg = server
    d = rv.bench_dir
    d.mkdir(parents=True, exist_ok=True)
    a, b = "a" * 64, "b" * 64
    report = {"created_at": "2026-12-04T22:40:00", "seconds_per_sound": 10, "corpus": 2, "categories": 1,
              "labels_note": "x", "total_seconds": 60,
              "models": {"clap-general": {"about": "", "licence": "apache-2.0", "p_at_k_other_folders": 0.5}},
              "queries": [{"asset": a, "catid": "DOORWood", "name": "porte.wav", "folder": "SonoCD/Portes",
                           "neighbours": {"clap-general": [{"asset": b, "catid": "DOORWood", "name": "x.wav",
                                                            "folder": "SonoCD/X", "sim": 0.9}]}}]}
    (d / "embed-latest.json").write_text(json.dumps(report))
    return base, rv, a


def test_bench_page_and_report(bench_report):
    base, _, a = bench_report
    code, body, _ = call(base, "/bench")
    assert code == 200 and b"empreintes" in body
    code, body, _ = call(base, "/api/bench")
    data = json.loads(body)
    assert data["available"] and data["queries"][0]["asset"] == a and data["votes"] == {}


def test_votes_are_appended_and_checked(bench_report):
    base, rv, a = bench_report
    assert call(base, "/api/bench/vote", {"query": a, "model": "clap-general"})[0] == 200
    assert call(base, "/api/bench/vote", {"query": a, "model": "none"})[0] == 200
    assert json.loads(call(base, "/api/bench")[1])["votes"] == {a: "none"}          # the latest vote wins
    assert len((rv.bench_dir / "votes.jsonl").read_text().splitlines()) == 2
    import urllib.error
    for bad in ({"query": a, "model": "other"}, {"query": "c" * 64, "model": "none"}, {"query": "../x", "model": "none"}):
        with pytest.raises(urllib.error.HTTPError) as e:
            call(base, "/api/bench/vote", bad)
        assert e.value.code == 400


def test_no_report_yet(server):  # noqa: F811
    base = server[0]
    assert json.loads(call(base, "/api/bench")[1]) == {"available": False}


def test_lancedb_stores_and_finds_the_same_neighbours(tmp_path):
    pytest.importorskip("lancedb")
    corpus, queries = embed.sample(rows(), corpus=120, queries=12, per_folder=10)
    idx = {r["asset"]: i for i, r in enumerate(corpus)}
    q = [idx[x["asset"]] for x in queries]
    v = np.random.default_rng(1).normal(size=(len(corpus), 32)).astype("float32")
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    assert embed.store(str(tmp_path), "clap-general", v, corpus) == 120
    assert embed.lance_agrees(str(tmp_path), "clap-general", v, corpus, q) == 1.0
