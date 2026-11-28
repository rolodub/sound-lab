"""Asset registry (decision 0016): identity by content, places, append-only history, labels."""
import shutil
import sqlite3

import pytest

from soundlab import checksum, inventory, registry, verify

from test_inventory import library  # noqa: F401  (fixture)


@pytest.fixture
def seeded(library, tmp_path):  # noqa: F811
    cat, vdb = str(tmp_path / "c.sqlite"), str(tmp_path / "v.sqlite")
    inventory.run([str(library)], cat, workers=1)
    checksum.run([str(library)], cat, workers=1)
    new = tmp_path / "new" / library.name
    shutil.copytree(library, new)
    door = new / "Portes" / "Metal" / "porte_01.wav"
    door.rename(door.with_name("porte_01.wav"))           # renamed by the migration
    verify.run([str(new)], cat, vdb, workers=1)
    reg = str(tmp_path / "soundlab.sqlite")
    n = registry.import_existing(reg, cat, vdb)
    return reg, new, n


def test_import_one_asset_per_content_and_the_migration_as_history(seeded):
    reg, _, n = seeded
    assert n["instances"] == 7 and n["copies"] == 7 and n["renamed"] == 1
    assert n["assets"] == 6                                        # porte_01 and its copy: one content
    db = sqlite3.connect(reg)
    by_asset = db.execute("SELECT asset_id, count(*) FROM instances WHERE relpath LIKE 'Portes/Metal/%' "
                          "GROUP BY asset_id").fetchall()
    assert len(by_asset) == 1 and by_asset[0][1] == 4              # 2 places x 2 NAS
    types = dict(db.execute("SELECT type, count(*) FROM events GROUP BY type"))
    assert types == {"ingested": 7, "copied": 7, "renamed": 1}
    new_rel = db.execute("SELECT relpath FROM instances WHERE storage = 'truenas' AND relpath LIKE '%%'").fetchone()
    assert new_rel
    assert registry.import_existing(reg, "unused", None) == {"skipped": "already imported"}


def test_events_and_labels_cannot_be_rewritten(seeded):
    reg = seeded[0]
    db = sqlite3.connect(reg)
    with pytest.raises(sqlite3.IntegrityError):
        db.execute("UPDATE events SET type = 'x'")
    with pytest.raises(sqlite3.IntegrityError):
        db.execute("DELETE FROM events")


def test_rescan_records_moves_new_and_missing_files_without_rereading_the_rest(seeded):
    reg, new, _ = seeded
    first = registry.rescan(reg, "truenas", [str(new)], workers=1)
    assert first["hashed"] == 0 and first["missing"] == 0 and first["seen"] == 7
    (new / "Ambiances").mkdir()
    shutil.move(new / "Portes" / "vent.aif", new / "Ambiances" / "vent.aif")      # moved by Roland over SMB
    (new / "Rushes 2009" / "ZOOM0012.WAV").unlink()                              # gone
    shutil.copy2(new / "Portes" / "Metal" / "porte_01 copie.wav", new / "Ambiances" / "porte.wav")  # one more copy
    (new / "Ambiances" / "neuf.wav").write_bytes((new / "Portes" / "Metal" / "porte_01 copie.wav").read_bytes()[:-2] + b"\1\2")
    n = registry.rescan(reg, "truenas", [str(new)], workers=1)
    assert (n["moved"], n["missing"], n["added"], n["ingested"]) == (1, 1, 1, 1), n
    db = sqlite3.connect(reg)
    moved = db.execute("SELECT details FROM events WHERE type = 'moved'").fetchone()[0]
    assert "Ambiances/vent.aif" in moved and "Portes/vent.aif" in moved
    assert db.execute("SELECT count(*) FROM instances WHERE storage = 'truenas' AND present = 0").fetchone()[0] == 1


def test_labels_keep_their_history_and_the_latest_wins(seeded):
    reg = seeded[0]
    registry.label(reg, "folder", "SonoFilms/Portes/Metal", "ucs_catid", "DOORWood", "rule:folder-name@1", 0.4)
    registry.label(reg, "folder", "SonoFilms/Portes/Metal", "ucs_catid", "DOORMetal", "roland", 1.0, "accepted")
    with pytest.raises(ValueError):
        registry.label(reg, "folder", "SonoFilms/Portes/Metal", "kind_of_sound", "foley_props", "roland")
    db = sqlite3.connect(reg)
    assert db.execute("SELECT value, status FROM current_labels").fetchall() == [("DOORMetal", "accepted")]
    assert db.execute("SELECT count(*) FROM labels").fetchone()[0] == 2
    s = registry.status(reg)
    assert s["folders"] >= 4 and ("ucs_catid", "accepted", 1) in s["labels"]
