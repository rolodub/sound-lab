"""Review screen (decision 0016 step 3): API, Roland's decisions, audio, access."""
import base64
import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from soundlab import registry, review

from test_registry import seeded  # noqa: F401
from test_inventory import library  # noqa: F401


@pytest.fixture
def server(seeded):  # noqa: F811
    reg, new, _ = seeded
    registry.propose_ucs(reg)
    rv = review.Review(reg, str(new.parent))
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), review.make_handler(rv, "secret-pass"))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", rv, reg
    httpd.shutdown()


def call(base, path, body=None, password="secret-pass", headers=None):
    req = urllib.request.Request(base + path, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Authorization": "Basic " + base64.b64encode(f"roland:{password}".encode()).decode(),
                                          "Content-Type": "application/json", **(headers or {})})
    with urllib.request.urlopen(req) as r:
        return r.status, r.read(), dict(r.headers)


def test_password_required(server):
    base = server[0]
    with pytest.raises(urllib.error.HTTPError) as e:
        call(base, "/api/folders", password="wrong")
    assert e.value.code == 401


def test_page_and_folders(server):
    base = server[0]
    code, body, _ = call(base, "/dossiers")
    assert code == 200 and b"revue des dossiers" in body and b"folder review" in body      # FR and EN
    code, body, _ = call(base, "/")
    assert code == 200 and b"Grands ensembles" in body and b"Big sets" in body             # the front page
    data = json.loads(call(base, "/api/folders?role=all&status=all")[1])
    assert data["total"] >= 4 and all("target" in r for r in data["rows"])


def test_ucs_search_in_both_languages(server):
    base = server[0]
    fr = json.loads(call(base, "/api/ucs?q=" + urllib.request.quote("porte métal"))[1])
    en = json.loads(call(base, "/api/ucs?q=metal%20door")[1])
    assert any(u["catid"] == "DOORMetl" for u in fr) and any(u["catid"] == "DOORMetl" for u in en)
    assert "PORTES" in fr[0]["fr"] or "DOORS" in fr[0]["en"]


def test_roland_decision_is_recorded_and_wins(server, monkeypatch):
    from soundlab import ucs
    base, rv, reg = server
    target = "SonoFilms/Portes/Metal"
    call(base, "/api/label", {"target_kind": "folder", "target": target, "field": "ucs_catid", "value": "DOORMetl"})
    row = next(r for r in json.loads(call(base, "/api/folders?role=all&status=all&q=metal")[1])["rows"] if r["target"] == target)
    assert row["catid"] == "DOORMetl" and row["catid_source"] == "roland" and row["done"]
    monkeypatch.setattr(ucs, "RULE", "rule:ucs-terms@99")                 # a new machine pass...
    registry.propose_ucs(reg)
    row = next(r for r in json.loads(call(base, "/api/folders?role=all&status=all&q=metal")[1])["rows"] if r["target"] == target)
    assert row["catid"] == "DOORMetl" and row["catid_source"] == "roland"     # ...does not override Roland


def test_bad_decisions_are_refused(server):
    base = server[0]
    for body in ({"target_kind": "folder", "target": "SonoFilms/Portes/Metal", "field": "ucs_catid", "value": "NOPE"},
                 {"target_kind": "folder", "target": "../../etc", "field": "ucs_catid", "value": "DOORMetl"},
                 {"target_kind": "folder", "target": "SonoFilms/Portes/Metal", "field": "rights", "value": "x"}):
        with pytest.raises(urllib.error.HTTPError) as e:
            call(base, "/api/label", body)
        assert e.value.code == 400


def test_audio_with_ranges(server):
    base, rv, _ = server
    detail = json.loads(call(base, "/api/folder?target=" + urllib.request.quote("SonoFilms/Portes/Metal"))[1])
    f = next(x for x in detail["files"] if x["playable"])
    code, body, h = call(base, f"/api/audio/{f['asset']}", headers={"Range": "bytes=0-15"})
    assert code == 206 and body[:4] == b"RIFF" and len(body) == 16 and h["Content-Range"].startswith("bytes 0-15/")
    with pytest.raises(urllib.error.HTTPError):
        call(base, "/api/audio/" + "0" * 64)


# --- big sets (Roland, 2026-12-10) ------------------------------------------------------------
def test_big_sets_overview_tree_sample_and_branch_decisions(server):
    base, rv, reg = server
    sets_ = {s["set"]: s for s in json.loads(call(base, "/api/sets")[1])["sets"]}
    assert "production_rushes" in sets_                                  # "Rushes 2009"
    assert sum(s["audio"] for s in sets_.values()) >= 3 and all(s["confirmed"] == 0 for s in sets_.values())
    door_set = rv.assigned()["SonoFilms/Portes/Metal"]["set"]
    top = json.loads(call(base, f"/api/sets/tree?set={door_set}&prefix=")[1])
    assert [r["target"] for r in top["rows"]] == ["SonoFilms"] and top["rows"][0]["has_sub"]
    down = json.loads(call(base, f"/api/sets/tree?set={door_set}&prefix=SonoFilms")[1])
    assert "SonoFilms/Portes" in [r["target"] for r in down["rows"]]
    snd = json.loads(call(base, f"/api/sets/sample?set={door_set}&prefix=SonoFilms/Portes&n=5")[1])["sounds"]
    assert snd and all(s["folder"].startswith("SonoFilms/Portes") for s in snd)
    assert len({s["folder"] for s in snd}) == len(snd)                    # one sound per folder

    # One decision on a branch without files of its own moves everything below it.
    call(base, "/api/label", {"target_kind": "folder", "target": "SonoFilms/Portes", "field": "big_set", "value": "foley"})
    a = rv.assigned()
    assert a["SonoFilms/Portes/Metal"] == {**a["SonoFilms/Portes/Metal"], "set": "foley", "by": "SonoFilms/Portes"}
    foley = {s["set"]: s for s in json.loads(call(base, "/api/sets")[1])["sets"]}["foley"]
    assert foley["confirmed"] == foley["audio"] > 0
    # A decision lower down overrides it; withdrawing it falls back to the branch.
    call(base, "/api/label", {"target_kind": "folder", "target": "SonoFilms/Portes/Metal", "field": "big_set",
                              "value": "commercial_library"})
    assert rv.assigned()["SonoFilms/Portes/Metal"]["set"] == "commercial_library"
    call(base, "/api/label", {"target_kind": "folder", "target": "SonoFilms/Portes/Metal", "field": "big_set", "value": None})
    assert rv.assigned()["SonoFilms/Portes/Metal"]["set"] == "foley"
    # Unknown sets and folders are refused.
    for body in ({"target_kind": "folder", "target": "SonoFilms/Portes", "field": "big_set", "value": "music"},
                 {"target_kind": "folder", "target": "SonoFilms/Port", "field": "big_set", "value": "foley"},
                 {"target_kind": "asset", "target": "SonoFilms/Portes", "field": "big_set", "value": "foley"}):
        with pytest.raises(urllib.error.HTTPError) as e:
            call(base, "/api/label", body)
        assert e.value.code == 400
    with pytest.raises(urllib.error.HTTPError):
        call(base, "/api/sets/tree?set=nope")


def test_big_set_proposals_from_role_and_kind():
    from soundlab import sets
    lab = lambda role=None, kind=None: {**({"folder_role": {"value": role}} if role else {}),   # noqa: E731
                                        **({"kind_of_sound": {"value": kind}} if kind else {})}
    assert sets.proposal(lab("production_rushes", "production_sound")) == "production_rushes"
    assert sets.proposal(lab("thematic", "production_sound")) == "wild_tracks"     # sons seuls
    assert sets.proposal(lab("thematic", "foley")) == "foley"
    assert sets.proposal(lab("thematic")) == "named_effects"
    assert sets.proposal(lab("unknown")) == "loose" and sets.proposal({}) == "loose"
    assert sets.proposal(lab("ignored", "foley")) == "ignored"
    assert sets.ancestors("S/a/b") == ["S/a/b", "S/a", "S"]
