import io
import os
import shutil
import sqlite3
import struct

import pytest

from soundlab import headers, inventory, report


def chunk(cid: bytes, body: bytes) -> bytes:
    return cid + struct.pack("<I", len(body)) + body + (b"\0" if len(body) & 1 else b"")


def fmt(channels=2, rate=96000, bits=24, extensible=False) -> bytes:
    align = channels * bits // 8
    base = struct.pack("<HHIIHH", 0xFFFE if extensible else 1, channels, rate, rate * align, align, bits)
    if extensible:     # cbSize, valid bits, channel mask, SubFormat GUID (PCM)
        base += struct.pack("<HHI", 22, bits, 0) + struct.pack("<H", 1) + b"\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"
    return chunk(b"fmt ", base)


def bext(description: str, originator="Roland", date="2009-03-14", time="10:22:05", tref=96000 * 3600) -> bytes:
    d = description.encode().ljust(256, b"\0") + originator.encode().ljust(32, b"\0") + b"".ljust(32, b"\0")
    d += date.encode().ljust(10, b"\0") + time.encode().ljust(8, b"\0") + struct.pack("<Q", tref)
    return chunk(b"bext", d.ljust(602, b"\0"))


def wav(*chunks: bytes, frames=96000, align=6, form=b"RIFF") -> bytes:
    body = b"WAVE" + b"".join(chunks) + chunk(b"data", b"\0" * frames * align)
    return form + struct.pack("<I", len(body)) + body


def test_bwf_with_description_ixml_and_markers():
    ixml = b"<BWFXML><PROJECT>Le Film</PROJECT><SCENE>42A</SCENE><TAKE>3</TAKE><NOTE>porte metal lourde</NOTE></BWFXML>"
    data = wav(fmt(), bext("DOORMetl Heavy slam, interior"), chunk(b"iXML", ixml), chunk(b"cue ", struct.pack("<I", 2) + b"\0" * 48))
    info = headers.read_wav(io.BytesIO(data))
    assert info["container"] == "wav" and info["codec"] == "pcm" and info["channels"] == 2
    assert (info["sample_rate"], info["bits"], info["frames"], info["duration_s"]) == (96000, 24, 96000, 1.0)
    assert info["bext_description"] == "DOORMetl Heavy slam, interior" and info["bext_originator"] == "Roland"
    assert info["bext_date"] == "2009-03-14 10:22:05" and info["time_reference"] == 96000 * 3600
    assert info["has_ixml"] and info["ixml_scene"] == "42A" and info["ixml_take"] == "3" and info["ixml_note"] == "porte metal lourde"
    assert info["markers"] == 2


def test_extensible_and_rf64():
    info = headers.read_wav(io.BytesIO(wav(fmt(6, 48000, 24, extensible=True), frames=480, align=18)))
    assert (info["codec"], info["channels"], info["duration_s"]) == ("pcm", 6, 0.01)
    # RF64: the data size is in ds64 (here a small file written the RF64 way)
    frames, align = 4800, 4
    ds64 = chunk(b"ds64", struct.pack("<QQQI", 0, frames * align, frames, 0))
    body = b"WAVE" + ds64 + fmt(2, 48000, 16) + b"data" + struct.pack("<I", 0xFFFFFFFF) + b"\0" * frames * align
    info = headers.read_wav(io.BytesIO(b"RF64" + struct.pack("<I", 0xFFFFFFFF) + body))
    assert info["container"] == "rf64" and info["frames"] == frames and info["duration_s"] == 0.1


def ext80(rate: float) -> bytes:
    import math
    m, e = math.frexp(rate)
    return struct.pack(">H", e - 1 + 16383) + int(m * 2 ** 64).to_bytes(8, "big")


def aiff(rate=44100, frames=44100, channels=1, bits=16, annotation=b"Wind in pines, distant") -> bytes:
    comm = struct.pack(">HIH", channels, frames, bits) + ext80(rate)
    body = b"AIFF" + b"COMM" + struct.pack(">I", len(comm)) + comm
    body += b"ANNO" + struct.pack(">I", len(annotation)) + annotation + (b"\0" if len(annotation) & 1 else b"")
    ssnd = b"\0" * 8 + b"\0" * (frames * channels * bits // 8)
    body += b"SSND" + struct.pack(">I", len(ssnd)) + ssnd
    return b"FORM" + struct.pack(">I", len(body)) + body


def test_aiff():
    info = headers.read_aiff(io.BytesIO(aiff()))
    assert (info["container"], info["sample_rate"], info["channels"], info["bits"], info["duration_s"]) == ("aiff", 44100, 1, 16, 1.0)
    assert info["bext_description"] == "Wind in pines, distant"


def test_not_a_wave_is_refused():
    with pytest.raises(headers.HeaderError):
        headers.read_wav(io.BytesIO(b"RIFF\0\0\0\0AVI LIST"))


@pytest.fixture
def library(tmp_path):
    root = tmp_path / "SonoFilms"
    (root / "Portes" / "Metal").mkdir(parents=True)
    (root / "Rushes 2009").mkdir()
    (root / "@Recycle").mkdir()
    (root / "Sessions").mkdir()
    door = wav(fmt(), bext("Heavy metal door"))
    (root / "Portes" / "Metal" / "porte_01.wav").write_bytes(door)
    (root / "Portes" / "Metal" / "porte_01 copie.wav").write_bytes(door)          # duplicate
    (root / "Rushes 2009" / "ZOOM0012.WAV").write_bytes(wav(fmt(2, 48000, 16), frames=48000 * 3, align=4))
    (root / "Portes" / "vent.aif").write_bytes(aiff())
    (root / "Sessions" / "Bobine 3.ptx").write_bytes(b"PTX" * 40)
    (root / "Sessions" / "Bobine 3.aaf").write_bytes(b"AAF" * 40)
    (root / "@Recycle" / "old.wav").write_bytes(door)                               # never walked
    (root / "Portes" / "._porte_01.wav").write_bytes(b"\0" * 10)                     # AppleDouble
    (root / "Portes" / "notes.txt").write_text("x")
    return root


def test_inventory_report_and_resume(library, tmp_path):
    cat = str(tmp_path / "out" / "catalog.sqlite")
    totals = inventory.run([str(library)], cat, workers=2)
    assert totals == {"seen": 7, "read": 7, "errors": 0}
    db = sqlite3.connect(cat)
    rows = {r[0]: r[1:] for r in db.execute("SELECT relpath, kind, sample_rate, duration_s, bext_description FROM files")}
    assert rows["Portes/Metal/porte_01.wav"] == ("audio", 96000, 1.0, "Heavy metal door")
    assert rows["Rushes 2009/ZOOM0012.WAV"][:3] == ("audio", 48000, 3.0)
    assert rows["Portes/vent.aif"][0] == "audio" and rows["Sessions/Bobine 3.aaf"][0] == "session"
    assert rows["Portes/notes.txt"][0] == "other" and not any("Recycle" in k or "._" in k for k in rows)
    q = [r[0] for r in db.execute("SELECT quick_id FROM files WHERE relpath LIKE 'Portes/Metal/%'")]
    assert len(q) == 2 and q[0] == q[1]
    db.close()
    # Resume: nothing changed, nothing read again; a deleted file leaves the catalog.
    assert inventory.run([str(library)], cat)["read"] == 0
    os.remove(library / "Portes" / "notes.txt")
    assert inventory.run([str(library)], cat)["seen"] == 6
    md = report.build(cat)
    assert "| SonoFilms | 6 |" in md and "1 groups, 1 extra copies" in md
    assert "| .ptx | 1 | SonoFilms |" in md and "With a description" in md


@pytest.mark.skipif(not shutil.which("ffprobe") or not shutil.which("ffmpeg"), reason="ffmpeg not installed")
def test_ffprobe_for_other_formats(tmp_path):
    import subprocess
    out = tmp_path / "tone.flac"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=2", "-ar", "48000",
                    str(out)], check=True)
    info = headers.read_headers(str(out))
    assert info["codec"] == "flac" and info["sample_rate"] == 48000 and abs(info["duration_s"] - 2) < 0.05


def resource_fork_with_strings(strings: dict) -> bytes:
    """A minimal Mac resource fork holding 'STR ' resources (name -> value)."""
    data = b"".join(struct.pack(">I", len(v) + 1) + bytes([len(v)]) + v.encode() for v in strings.values())
    names = b"".join(bytes([len(k)]) + k.encode() for k in strings)
    n = len(strings)
    type_list = struct.pack(">H", 0) + b"STR " + struct.pack(">HH", n - 1, 2 + 8)
    refs, doff, noff = b"", 0, 0
    for k, v in strings.items():
        refs += struct.pack(">hH", 1000, noff) + bytes([0]) + doff.to_bytes(3, "big") + b"\0\0\0\0"
        doff += 4 + 1 + len(v)
        noff += 1 + len(k)
    map_head_len = 16 + 4 + 2 + 2 + 2 + 2
    typelist_off = map_head_len
    namelist_off = typelist_off + len(type_list) + len(refs)
    data_off = 256
    map_off = data_off + len(data)
    rmap = b"\0" * 16 + b"\0" * 4 + b"\0\0" + b"\0\0" + struct.pack(">HH", typelist_off, namelist_off) + type_list + refs + names
    head = struct.pack(">IIII", data_off, map_off, len(data), len(rmap))
    return head + b"\0" * (data_off - 16) + data + rmap


def appledouble(fork: bytes) -> bytes:
    header = struct.pack(">II", 0x00051607, 0x00020000) + b"\0" * 16 + struct.pack(">H", 1)
    entry_off = len(header) + 12
    return header + struct.pack(">III", 2, entry_off, len(fork)) + fork


def test_classic_mac_files_are_found(tmp_path):
    root = tmp_path / "SonoCD"
    d = root / "SONS DU MONDE" / "AK400 Pekin"
    d.mkdir(parents=True)
    (d / "Marche puces 8 MS").write_bytes(wav(fmt(2, 48000, 16), frames=48000, align=4))      # WAV, no extension
    fork = appledouble(resource_fork_with_strings({"sample-rate": "44100.000", "sample-size": "2", "channels": "1"}))
    for ch in ("L", "R"):                                                                      # SD2 split mono
        (d / f"Ecole Musique couloir.{ch}").write_bytes(b"\x01" * 44100 * 2 * 3)               # 3 s of 16-bit mono
        (d / f"._Ecole Musique couloir.{ch}").write_bytes(fork)
    (d / "Orphan.sd2").write_bytes(b"\x01" * 1000)                                             # resource fork lost
    cat = str(tmp_path / "c.sqlite")
    inventory.run([str(root)], cat)
    db = sqlite3.connect(cat)
    rows = {r[0].rsplit("/", 1)[1]: r[1:] for r in db.execute(
        "SELECT relpath, kind, container, sample_rate, channels, bits, duration_s, channel_suffix, sniffed, error FROM files")}
    assert rows["Marche puces 8 MS"][:3] == ("audio", "wav", 48000) and rows["Marche puces 8 MS"][7] == 1
    assert rows["Ecole Musique couloir.L"][:7] == ("audio", "sd2", 44100, 1, 16, 3.0, "L")
    assert rows["Ecole Musique couloir.R"][6] == "R"
    assert rows["Orphan.sd2"][0] == "audio" and "resource fork" in rows["Orphan.sd2"][8]
    md = report.build(cat)
    assert "Sound Designer II (format read from the resource fork): **2**" in md
    assert "**2**, in **1** multichannel sounds" in md


def test_unreadable_folders_are_reported(tmp_path):
    root = tmp_path / "Share"
    (root / "ok").mkdir(parents=True)
    (root / "ok" / "a.wav").write_bytes(wav(fmt()))
    locked = root / "locked"
    locked.mkdir()
    (locked / "b.wav").write_bytes(wav(fmt()))
    cat = str(tmp_path / "c.sqlite")
    inventory.run([str(root)], cat)
    locked.chmod(0)
    try:
        if os.access(locked, os.R_OK):          # running as root: permissions do not apply
            pytest.skip("cannot simulate an unreadable folder as root")
        inventory.run([str(root)], cat)
        db = sqlite3.connect(cat)
        assert db.execute("SELECT path FROM walk_errors").fetchall() == [("locked",)]
        assert db.execute("SELECT count(*) FROM files").fetchone()[0] == 2     # its files are kept, not "gone"
        assert "| Share | locked |" in report.build(cat)
    finally:
        locked.chmod(0o755)


def test_out_of_range_header_value_does_not_stop_the_run(tmp_path, monkeypatch):
    from soundlab import inventory
    root = tmp_path / "Share"
    root.mkdir()
    (root / "a.wav").write_bytes(b"x" * 100)
    (root / "b.wav").write_bytes(b"y" * 100)
    monkeypatch.setattr(inventory, "read_headers", lambda p: {"frames": 2 ** 70, "channels": 2})
    catalog = str(tmp_path / "c.sqlite")
    inventory.run([str(root)], catalog, workers=1)
    rows = sqlite3.connect(catalog).execute("SELECT relpath, frames, channels FROM files ORDER BY 1").fetchall()
    assert rows == [("a.wav", None, 2), ("b.wav", None, 2)]


def test_afp_encoded_hidden_names_are_skipped(tmp_path):
    from soundlab.inventory import walk
    (tmp_path / ":2eDS_Store").write_bytes(b"x")
    (tmp_path / ":2eAppleDouble").mkdir()
    (tmp_path / ":2eAppleDouble" / "a.wav").write_bytes(b"x")
    (tmp_path / "AK401:01 TV Foot.L").write_bytes(b"x")
    assert sorted(r for r, _, _ in walk(str(tmp_path))) == ["AK401:01 TV Foot.L"]


def pmf(tracks: list[bytes], rate=48000, bits=24, block=65535) -> bytes:
    """A minimal Pyramix compound file: interleaved blocks, block tables, MH_, directory."""
    w = bits // 8
    frames = len(tracks[0]) // w
    body, tables = bytearray(), {}
    chunks = [[t[i:i + block] for i in range(0, len(t), block)] for t in tracks]
    for i in range(max(map(len, chunks))):
        for n, c in enumerate(chunks):
            if i < len(c):
                tables.setdefault(f"A_{n}", []).append((len(body), len(c[i])))
                body += c[i].ljust(block, b"\0")
    mh = bytearray(0x4B8)
    struct.pack_into("<II", mh, 0x490, rate, bits)
    struct.pack_into("<Q", mh, 0x4A8, frames)
    tables["MH_"] = [(len(body), len(mh))]
    body += mh
    streams = {n: sum(u for _, u in b) for n, b in tables.items()}
    table_at = {}
    for n, b in tables.items():
        table_at[n] = len(body)
        raw = bytearray()
        for k, (off, used) in enumerate(b):
            raw += struct.pack("<IIII", len(b) if k == 0 else 0, off & 0xFFFFFFFF, off >> 32, used)
        body += raw
    for n in tables:
        e = bytearray(0x268)
        struct.pack_into("<I", e, 0, 11)
        e[4:4 + 2 * len(n)] = n.encode("utf-16-le")
        struct.pack_into("<QQ", e, 4 + 0x218, streams[n], table_at[n])
        body += e
    return bytes(body)


def test_pyramix_pmf(tmp_path):
    from soundlab import pyramix
    left = b"".join((i * 7).to_bytes(3, "little", signed=True) for i in range(50000))
    right = b"".join((-i * 5).to_bytes(3, "little", signed=True) for i in range(50000))
    p = tmp_path / "Avion MS.pmf"
    p.write_bytes(pmf([left, right]))
    info = headers.read_headers(str(p))
    assert (info["sample_rate"], info["bits"], info["channels"], info["frames"]) == (48000, 24, 2, 50000)
    out = tmp_path / "out.wav"
    pyramix.to_wav(str(p), str(out))
    with open(out, "rb") as f:
        w = headers.read_wav(f)
    assert (w["channels"], w["bits"], w["frames"]) == (2, 24, 50000)
    raw = out.read_bytes()
    data = raw[raw.index(b"data") + 8:]
    assert data[:6] == left[:3] + right[:3] and data[-6:] == left[-3:] + right[-3:]
    assert data[6 * 21845:6 * 21846] == left[3 * 21845:3 * 21846] + right[3 * 21845:3 * 21846]   # across a block join


def test_pmf_found_by_the_inventory_after_reclassification(tmp_path):
    root = tmp_path / "SonoFilms"
    root.mkdir()
    (root / "a.pmf").write_bytes(pmf([b"\1\0\0" * 1000]))
    cat = str(tmp_path / "c.sqlite")
    inventory.run([str(root)], cat, workers=1)
    db = sqlite3.connect(cat)
    db.execute("UPDATE files SET kind = 'other', channels = NULL")      # as filed before .pmf was known
    db.commit()
    inventory.run([str(root)], cat, workers=1)
    assert db.execute("SELECT kind, channels FROM files").fetchall() == [("audio", 1)]


def test_full_checksum_confirms_duplicates_and_resumes(library, tmp_path):
    from soundlab import checksum
    cat = str(tmp_path / "c.sqlite")
    inventory.run([str(library)], cat, workers=2)
    first = checksum.run([str(library)], cat, workers=1)
    assert first["hashed"] > 0 and first["errors"] == 0
    assert checksum.run([str(library)], cat, workers=1)["hashed"] == 0          # resumable
    assert "Duplicates (full checksum, certain)" in report.build(cat)


def test_verify_compares_the_new_copy_with_the_catalog(library, tmp_path):
    """NAS migration (decision 0012): the new copy is re-hashed and compared, file by file."""
    import shutil
    from soundlab import checksum, verify
    cat = str(tmp_path / "c.sqlite")
    inventory.run([str(library)], cat, workers=2)
    checksum.run([str(library)], cat, workers=1)
    new = tmp_path / "new" / library.name                    # same share name on the new NAS
    shutil.copytree(library, new)
    import sqlite3
    rel = [r for (r,) in sqlite3.connect(cat).execute(
        "SELECT relpath FROM checksums WHERE error IS NULL AND size > 0 ORDER BY relpath")]
    changed, gone = new / rel[0], new / rel[1]
    changed.write_bytes(bytes([changed.read_bytes()[0] ^ 1]) + changed.read_bytes()[1:])  # same size
    gone.unlink()                                            # missing on the new copy
    db = str(tmp_path / "v.sqlite")
    out = verify.run([str(new)], cat, db, workers=2)
    s = out["by_status"]
    assert s.get("diff") == 1 and s.get("missing") == 1 and s["ok"] == out["catalogued"] - 2
    assert verify.export_problems(db, str(tmp_path / "p.csv")) == 2
    again = verify.run([str(new)], cat, db, workers=1)       # resumable: ok files are not re-read
    assert again["by_status"] == s


def test_verify_finds_a_file_renamed_by_the_migration(library, tmp_path):
    """Old Mac names (":", legacy accents, trailing space, a folder named "?") reach the new NAS with
    other characters: found by the letters and digits of each component, proven by the fingerprint."""
    import shutil
    import sqlite3
    from soundlab import checksum, verify
    first = next(p for p in sorted(library.rglob("*")) if p.is_file() and p.stat().st_size > 0)
    (library / "?").mkdir()
    shutil.copy2(first, library / "?" / ("odd" + first.suffix))
    cat = str(tmp_path / "c.sqlite")
    inventory.run([str(library)], cat, workers=2)
    checksum.run([str(library)], cat, workers=1)
    new = tmp_path / "new" / library.name
    shutil.copytree(library, new)
    (new / "?").rename(new / "\uf025")                              # a folder without any letter
    rel = [r for (r,) in sqlite3.connect(cat).execute(
        "SELECT relpath FROM checksums WHERE error IS NULL AND size > 0 AND relpath NOT LIKE '?/%' ORDER BY relpath")]
    a, b = new / rel[0], new / rel[1]
    a.rename(a.with_name(a.stem + "\uf022" + a.suffix))          # a character changed
    b.write_bytes(b"other content")                                 # a different file
    b.rename(b.with_name(b.stem + "?" + b.suffix))                 # same key, wrong content
    db = str(tmp_path / "v.sqlite")
    s = verify.run([str(new)], cat, db, workers=1)["by_status"]
    assert s.get("renamed") == 2 and s.get("missing") == 1, s
    assert verify.export_renamed(db, str(tmp_path / "r.csv")) == 2
    assert verify.export_problems(db, str(tmp_path / "p.csv")) == 1
