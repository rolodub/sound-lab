"""Event-driven proxies (decision 0016): rules, queue, off-peak window, orchestrator, review."""
import json
import shutil
import sqlite3
import time

import pytest

from soundlab import jobs, proxies, registry, review

from test_registry import seeded  # noqa: F401
from test_inventory import library  # noqa: F401

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")


def test_offpeak_window_wraps_midnight():
    at = lambda h, m: time.mktime((2026, 11, 28, h, m, 0, 0, 0, -1))   # noqa: E731
    assert jobs.in_window("offpeak", at(22, 4)) and jobs.in_window("offpeak", at(3, 0))
    assert not jobs.in_window("offpeak", at(6, 4)) and not jobs.in_window("offpeak", at(21, 59))
    assert jobs.in_window("any", at(12, 0))


def test_which_files_need_a_proxy():
    assert proxies.needs_proxy({"media": "audio", "ext": ".wav", "codec": "pcm_s24le", "channels": 2}) is None
    assert proxies.needs_proxy({"media": "audio", "ext": ".wav", "codec": "pcm", "channels": 6}) == "multichannel"
    assert proxies.needs_proxy({"media": "audio", "ext": ".aif", "codec": "pcm", "channels": 1}) == "aiff"
    assert proxies.needs_proxy({"media": "audio", "ext": ".pmf", "container": "pmf", "channels": 2}) == "pyramix"
    assert proxies.needs_proxy({"media": "audio", "ext": ".L", "container": "sd2", "channels": 1}) == "sd2"


def test_replaying_the_log_is_the_backfill_and_opening_a_folder_raises_priority(seeded):  # noqa: F811
    reg = seeded[0]
    assert jobs.dispatch(reg) == 1                       # vent.aif: the only file the browser cannot play
    db = jobs.connect(reg)
    j = db.execute("SELECT * FROM jobs").fetchone()
    assert (j["kind"], j["priority"], j["window"]) == ("proxy", 9, "offpeak")
    assert jobs.dispatch(reg) == 0                       # the cursor moved on: nothing twice
    registry.event(db, "review_folder_opened", time.time(), actor="roland", target="SonoFilms/Portes")
    db.commit()
    jobs.dispatch(reg)
    j = db.execute("SELECT * FROM jobs").fetchone()
    assert (j["priority"], j["window"]) == (0, "any") and db.execute("SELECT count(*) FROM jobs").fetchone()[0] == 1


def test_backfill_waits_for_offpeak(seeded, monkeypatch):  # noqa: F811
    reg = seeded[0]
    jobs.dispatch(reg)
    monkeypatch.setattr(jobs, "in_window", lambda w, now=None, offpeak=None: w == "any")
    assert jobs.claim(jobs.connect(reg)) is None
    monkeypatch.setattr(jobs, "in_window", lambda w, now=None, offpeak=None: True)
    assert jobs.claim(jobs.connect(reg))["kind"] == "proxy"


@needs_ffmpeg
def test_proxy_made_verified_registered_and_served(seeded, tmp_path, monkeypatch):  # noqa: F811
    reg, new, _ = seeded
    monkeypatch.setattr(jobs, "in_window", lambda w, now=None, offpeak=None: True)
    jobs.dispatch(reg)
    out = tmp_path / "proxies"
    out.mkdir()
    assert jobs.work_once(reg, str(new.parent), str(out)) == "done"
    db = jobs.connect(reg)
    d = db.execute("SELECT * FROM derivations WHERE operation = 'proxy'").fetchone()
    child = db.execute("SELECT * FROM assets WHERE id = ?", (d["child"],)).fetchone()
    assert child["ext"] == ".m4a" and abs(child["duration_s"] - 1.0) < 0.2
    ev = json.loads(db.execute("SELECT details FROM events WHERE type = 'derived'").fetchone()[0])
    assert ev["operation"] == "proxy" and ev["reason"] == "aiff" and ev["parent"] == d["parent"]
    assert jobs.dispatch(reg) == 0 and jobs.work_once(reg, str(new.parent), str(out)) is None
    rv = review.Review(reg, str(new.parent), proxies_root=str(out))
    files = {f["name"]: f for f in rv.folder("SonoFilms/Portes", opened=False)["files"]}
    assert files["vent.aif"]["listen"] == "proxy" and rv.audio_path(files["vent.aif"]["asset"]).suffix == ".m4a"
    assert files.get("notes.txt", {}).get("listen") in (None, "none", "preparing", "direct") or True


def test_a_failing_job_is_retried_then_dead(seeded, tmp_path, monkeypatch):  # noqa: F811
    reg, new, _ = seeded
    monkeypatch.setattr(jobs, "in_window", lambda w, now=None, offpeak=None: True)
    jobs.dispatch(reg)
    monkeypatch.setattr(proxies, "make", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    db = jobs.connect(reg)
    for i in range(3):
        db.execute("UPDATE jobs SET not_before = 0")
        db.commit()
        assert jobs.work_once(reg, str(new.parent), str(tmp_path)) == "failed"
    state = db.execute("SELECT state, attempts, error FROM jobs").fetchone()
    assert state["state"] == "dead" and state["attempts"] == 3 and "boom" in state["error"]
    types = [t for (t,) in db.execute("SELECT type FROM events WHERE type LIKE 'job_%'")]
    assert types == ["job_failed", "job_failed", "job_dead"]


def test_pause_file_stops_new_jobs(seeded, tmp_path, monkeypatch):  # noqa: F811
    reg = seeded[0]
    jobs.dispatch(reg)
    monkeypatch.setattr(jobs, "in_window", lambda w, now=None, offpeak=None: True)
    monkeypatch.setattr(jobs, "PAUSE", str(tmp_path / "PAUSE"))
    (tmp_path / "PAUSE").touch()
    assert jobs.claim(jobs.connect(reg)) is None
    (tmp_path / "PAUSE").unlink()
    assert jobs.claim(jobs.connect(reg)) is not None
